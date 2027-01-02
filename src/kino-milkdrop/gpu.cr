require "garnet-graphics"
require "./visualizer"

module Milkdrop
  class Visualizer
    @gpu_tex_a : Garnet::Graphics::Texture? = nil
    @gpu_tex_b : Garnet::Graphics::Texture? = nil
    @gpu_comp_tex : Garnet::Graphics::Texture? = nil
    @gpu_blur_1 : Garnet::Graphics::Texture? = nil
    @gpu_blur_2 : Garnet::Graphics::Texture? = nil
    @gpu_blur_3 : Garnet::Graphics::Texture? = nil
    @gpu_blur_atlas : Garnet::Graphics::Texture? = nil
    @gpu_noise_tex : Garnet::Graphics::Texture? = nil
    @gpu_has_prev : Bool = false
    @gpu_material : Garnet::Graphics::Material? = nil
    @gpu_width : Int32 = 0
    @gpu_height : Int32 = 0
    @gpu_warp_positions : Garnet::Graphics::Stream(Float32)? = nil
    @gpu_warp_indices : Garnet::Graphics::Stream(UInt32)? = nil
    @gpu_linear_sampler = Garnet::Graphics::Sampler.new(Garnet::Graphics::Filter::Linear)
    @gpu_uniform_packer = GpuShader::UniformPacker.new
    @gpu_q_buf = Slice(Float32).new(32, 0.0_f32)
    @gpu_blur_param_bytes = Bytes.new(16)

    # Full GPU-accelerated MilkDrop render pass at arbitrary native resolution
    # (e.g. 4K/5K Retina at 60–120fps with minimal CPU usage).
    #
    # Runs EEL2 `per_frame` and 32×24 `per_pixel` equations on CPU (<0.1ms),
    # then executes hardware bilinear warp feedback, video echo, borders,
    # radial-gradient custom shapes, custom waves, and built-in waveforms on
    # the GPU via `Garnet::Graphics::Renderer`.
    def render_gpu(
      renderer : Garnet::Graphics::DrawingRenderer,
      width : Int32,
      height : Int32,
      dt : Float64,
      analyzer : AudioAnalyzer,
    ) : Garnet::Graphics::Material
      w = {width, 16}.max
      h = {height, 16}.max

      # Allocate ping-pong GPU textures only once per resolution (zero per-frame texture alloc/free)
      if @gpu_tex_a.nil? || @gpu_tex_b.nil? || @gpu_width != w || @gpu_height != h
        release_gpu(renderer)
        @gpu_width = w
        @gpu_height = h
        target = Garnet::Graphics::RenderTarget.new(w, h)
        bg_draw = [Garnet::Graphics::Draw.new(
          Garnet::Graphics::Drawing::QUAD,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white), tint: Garnet::Color::BLACK),
          Garnet::Math::Mat4.identity.translate(-1_f32, 1_f32).scale(2_f32, -2_f32),
        )]
        @gpu_tex_a = renderer.render(bg_draw, target)
        @gpu_tex_b = renderer.render(bg_draw, target)
        @gpu_has_prev = false
      end

      dt_c = dt.clamp(0.001, 0.1)
      @time += dt_c
      @preset_time += dt_c
      @frame_count += 1

      if @auto_cycle && @presets.size > 1 && @preset_time >= @cycle_interval
        next_preset
      end

      preset = current_preset

      # 1. Audio metrics + per_frame EEL2 equations + 32x24 warp mesh
      raw_bass = (analyzer.bass.to_f64 * 2.2).clamp(0.0, 4.0)
      raw_mid = (analyzer.mid.to_f64 * 2.2).clamp(0.0, 4.0)
      raw_treb = (analyzer.treble.to_f64 * 2.2).clamp(0.0, 4.0)

      alpha = 1.0 - Math.exp(-dt_c * 2.5)
      @bass_avg += (raw_bass - @bass_avg) * alpha
      @mid_avg += (raw_mid - @mid_avg) * alpha
      @treb_avg += (raw_treb - @treb_avg) * alpha

      fps = 1.0 / dt_c
      aspect_x = w >= h ? 1.0 : h.to_f64 / w.to_f64
      aspect_y = w >= h ? h.to_f64 / w.to_f64 : 1.0

      seed_frame_context(preset, fps, raw_bass, raw_mid, raw_treb, aspect_x, aspect_y)
      @pf_prog.run(@ctx)

      pf_zoom = @ctx.get(@s_zoom)
      pf_zoomexp = @ctx.get(@s_zoomexp)
      pf_rot = @ctx.get(@s_rot)
      pf_cx = @ctx.get(@s_cx)
      pf_cy = @ctx.get(@s_cy)
      pf_dx = @ctx.get(@s_dx)
      pf_dy = @ctx.get(@s_dy)
      pf_sx = @ctx.get(@s_sx)
      pf_sy = @ctx.get(@s_sy)
      pf_warp = @ctx.get(@s_warp)
      pf_decay = @ctx.get(@s_decay).clamp(0.0, 1.0).to_f32

      compute_warp_mesh(
        preset, pf_zoom, pf_zoomexp, pf_rot, pf_cx, pf_cy, pf_dx, pf_dy, pf_sx, pf_sy, pf_warp,
        aspect_x, aspect_y,
      )

      # Scale normalized [0..1, 0..1] top-left space into target pixel space [0..w, 0..h]
      # (render_into_texture applies the pixel-to-NDC orthographic projection).
      proj = Garnet::Math::Mat4.identity.scale(w.to_f32, h.to_f32)
      draws = [] of Garnet::Graphics::Draw
      temp_meshes = [] of Garnet::Graphics::Mesh
      temp_textures = [] of Garnet::Graphics::Texture

      prev = @gpu_has_prev ? @gpu_tex_a : nil
      dest = @gpu_tex_b.not_nil!

      @rand_frame = {
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
      }

      # 2. Feedback warp pass (GPU warp_ shader or hardware bilinear warp over 32x24 mesh)
      warp_shader_used = false
      if prev
        ensure_gpu_warp_topology!
        if (warp_sh = @gpu_warp_shader) && !@gpu_warp_failed && gpu_shader_ready?(renderer, warp_sh)
          # Raw unwrapped UVs so the GPU fragment shader handles wrap/clamp cleanly without seam artifacts
          raw_uvs = Array(Float32).new(@mesh_u.size * 2)
          @mesh_u.size.times do |i|
            raw_uvs << @mesh_u[i] << @mesh_v[i]
          end
          warp_mesh = Garnet::Graphics::Mesh.new(
            @gpu_warp_positions.not_nil!,
            Garnet::Graphics::Stream(Float32).new(raw_uvs),
            @gpu_warp_indices.not_nil!,
          )
          temp_meshes << warp_mesh
          blur_atlas = warp_sh.uses_blur? ? update_gpu_blur_atlas(renderer, prev, w, h, warp_sh.uses_blur1?, warp_sh.uses_blur2?, warp_sh.uses_blur3?) : nil
          noise_tex = ensure_gpu_noise_texture!
          params = pack_gpu_shader_params(preset, fps, raw_bass, raw_mid, raw_treb, aspect_x, aspect_y, w, h, pf_decay, is_warp: true)
          warp_pass = warp_sh.pass(params, blur_atlas: blur_atlas, noise_tex: noise_tex)
          warp_mat = Garnet::Graphics::Material.new(
            Garnet::Graphics::TextureRegion.new(prev),
            @gpu_linear_sampler,
            effect: warp_pass,
          )
          draws << Garnet::Graphics::Draw.new(warp_mesh, warp_mat, proj, Garnet::Graphics::DirectBlend::SourceOver, transient: true)
          warp_shader_used = true
        else
          append_gpu_default_warp(draws, temp_meshes, prev, proj, preset, pf_decay)
        end

        # 3. Video Echo pass
        echo_a = preset.video_echo_alpha.to_f32
        if echo_a > 0.01_f32
          echo_z = preset.video_echo_zoom.clamp(0.2, 4.0).to_f32
          inv_ez = 1.0_f32 / echo_z
          orient = preset.video_echo_orientation
          u0 = (0.0_f32 - 0.5_f32) * inv_ez + 0.5_f32
          u1 = (1.0_f32 - 0.5_f32) * inv_ez + 0.5_f32
          v0 = (0.0_f32 - 0.5_f32) * inv_ez + 0.5_f32
          v1 = (1.0_f32 - 0.5_f32) * inv_ez + 0.5_f32
          u0, u1 = u1, u0 if (orient & 1) != 0
          v0, v1 = v1, v0 if (orient & 2) != 0

          echo_mesh = Garnet::Graphics::Mesh.new(
            Garnet::Graphics::Stream(Float32).new([0_f32, 0_f32, 1_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32]),
            Garnet::Graphics::Stream(Float32).new([u0, v0, u1, v0, u1, v1, u0, v1]),
            Garnet::Graphics::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
          )
          temp_meshes << echo_mesh
          echo_mat = Garnet::Graphics::Material.new(
            Garnet::Graphics::TextureRegion.new(prev),
            @gpu_linear_sampler,
            tint: Garnet::Color.new(1.0_f32, 1.0_f32, 1.0_f32, echo_a),
          )
          draws << Garnet::Graphics::Draw.new(echo_mesh, echo_mat, proj, Garnet::Graphics::DirectBlend::SourceOver, transient: true)
        end
      else
        # First frame: solid black backdrop
        bg_mat = Garnet::Graphics::Material.new(
          Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white),
          tint: Garnet::Color::BLACK,
        )
        draws << Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, bg_mat, proj)
      end

      # 4. Outer & Inner Borders
      append_gpu_border(draws, proj, @ctx.get(@s_ob_size), @ctx.get(@s_ob_r), @ctx.get(@s_ob_g), @ctx.get(@s_ob_b), @ctx.get(@s_ob_a), inset: 0.0_f32)
      ob_inset = @ctx.get(@s_ob_size).clamp(0.0, 0.25).to_f32 * 0.5_f32
      append_gpu_border(draws, proj, @ctx.get(@s_ib_size), @ctx.get(@s_ib_r), @ctx.get(@s_ib_g), @ctx.get(@s_ib_b), @ctx.get(@s_ib_a), inset: ob_inset)

      # 5. Custom Shapes (0..3)
      append_gpu_custom_shapes(draws, temp_meshes, temp_textures, proj, preset, aspect_y, h)

      # 6. Custom Waves (0..3)
      append_gpu_custom_waves(draws, temp_meshes, temp_textures, proj, preset, analyzer, w, h)

      # 7. Built-in Waveform
      append_gpu_builtin_wave(draws, temp_meshes, temp_textures, proj, preset, analyzer, w, h)

      # Render all passes in-place into the persistent ping-pong GPU texture (zero texture alloc/dealloc).
      # If a custom GPU warp shader fails compilation on this backend, gracefully fall back to default warp.
      begin
        ops = Array(Garnet::Graphics::DrawingOp).new(draws.size)
        draws.each { |d| ops << Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(d)) }
        renderer.render_into_texture(Garnet::Graphics::Drawing.adopt(ops), dest, samples: 1)
      rescue ex
        if warp_shader_used && prev
          @gpu_warp_failed = true
          fallback_draws = [] of Garnet::Graphics::Draw
          append_gpu_default_warp(fallback_draws, temp_meshes, prev, proj, preset, pf_decay)
          draws[1..].each { |d| fallback_draws << d } if draws.size > 1
          ops = Array(Garnet::Graphics::DrawingOp).new(fallback_draws.size)
          fallback_draws.each { |d| ops << Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(d)) }
          renderer.render_into_texture(Garnet::Graphics::Drawing.adopt(ops), dest, samples: 1)
        else
          raise ex
        end
      end

      # Release transient per-frame meshes and vertex-tint textures
      temp_meshes.each { |m| renderer.release(m) }
      temp_textures.each { |t| renderer.release(t) }

      # Swap ping-pong buffers so @gpu_tex_a holds the latest un-comped feedback frame
      @gpu_tex_a, @gpu_tex_b = @gpu_tex_b, @gpu_tex_a
      @gpu_has_prev = true

      # 8. Optional GPU comp_ post-process shader (renders into separate @gpu_comp_tex
      # so it never pollutes next frame's warp feedback buffer)
      output_tex = dest
      if (comp_sh = @gpu_comp_shader) && !@gpu_comp_failed && gpu_shader_ready?(renderer, comp_sh)
        begin
          comp_tex = ensure_gpu_comp_texture!(renderer, w, h)
          blur_atlas = comp_sh.uses_blur? ? update_gpu_blur_atlas(renderer, dest, w, h, comp_sh.uses_blur1?, comp_sh.uses_blur2?, comp_sh.uses_blur3?) : nil
          noise_tex = ensure_gpu_noise_texture!
          params = pack_gpu_shader_params(preset, fps, raw_bass, raw_mid, raw_treb, aspect_x, aspect_y, w, h, pf_decay, is_warp: false)
          comp_pass = comp_sh.pass(params, blur_atlas: blur_atlas, noise_tex: noise_tex)
          comp_mat = Garnet::Graphics::Material.new(
            Garnet::Graphics::TextureRegion.new(dest),
            @gpu_linear_sampler,
            effect: comp_pass,
          )
          comp_draw = Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, comp_mat, proj, Garnet::Graphics::DirectBlend::SourceOver, transient: true)
          comp_ops = [Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(comp_draw)).as(Garnet::Graphics::DrawingOp)]
          renderer.render_into_texture(Garnet::Graphics::Drawing.adopt(comp_ops), comp_tex, samples: 1)
          output_tex = comp_tex
        rescue
          @gpu_comp_failed = true
        end
      end

      # Proactively pre-warm the next preset's GPU shaders in the background so
      # switching presets has zero shader-compilation hitch on frame 0.
      prewarm_next_preset_gpu!(renderer)

      mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(output_tex), @gpu_linear_sampler)
      @gpu_material = mat
      mat
    end

    private def gpu_shader_ready?(renderer : Garnet::Graphics::DrawingRenderer, sh : GpuShader::Compiled) : Bool
      if renderer.responds_to?(:prepare_fragment_2d)
        blur_ok = !sh.uses_blur? || renderer.prepare_fragment_2d(GpuShader.blur_downsample_fragment)
        sh_ok = renderer.prepare_fragment_2d(sh.fragment)
        blur_ok && sh_ok
      else
        true
      end
    end

    private def prewarm_next_preset_gpu!(renderer : Garnet::Graphics::DrawingRenderer) : Nil
      return unless renderer.responds_to?(:prepare_fragment_2d)
      return if @presets.size <= 1
      next_idx = (@preset_index + 1) % @presets.size
      return if @gpu_prewarmed_next_idx == next_idx
      @gpu_prewarmed_next_idx = next_idx

      nxt = @presets[next_idx]
      if wsh = GpuShader.compile(nxt.warp_shader_code, is_warp: true, name: "md_warp_#{nxt.name.hash}")
        renderer.prepare_fragment_2d(GpuShader.blur_downsample_fragment) if wsh.uses_blur?
        renderer.prepare_fragment_2d(wsh.fragment)
      end
      if csh = GpuShader.compile(nxt.comp_shader_code, is_warp: false, name: "md_comp_#{nxt.name.hash}")
        renderer.prepare_fragment_2d(GpuShader.blur_downsample_fragment) if csh.uses_blur?
        renderer.prepare_fragment_2d(csh.fragment)
      end
    end

    def release_gpu(renderer : Garnet::Graphics::DrawingRenderer) : Nil
      {@gpu_tex_a, @gpu_tex_b, @gpu_comp_tex, @gpu_blur_1, @gpu_blur_2, @gpu_blur_3, @gpu_blur_atlas, @gpu_noise_tex}.each do |tex|
        renderer.release(tex) if tex
      end
      @gpu_tex_a = nil
      @gpu_tex_b = nil
      @gpu_comp_tex = nil
      @gpu_blur_1 = nil
      @gpu_blur_2 = nil
      @gpu_blur_3 = nil
      @gpu_blur_atlas = nil
      @gpu_noise_tex = nil
      @gpu_has_prev = false
      @gpu_material = nil
    end

    private def append_gpu_default_warp(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      prev : Garnet::Graphics::Texture,
      proj : Garnet::Math::Mat4,
      preset : Preset,
      pf_decay : Float32,
    ) : Nil
      uv_arr = Array(Float32).new(@mesh_u.size * 2)
      @mesh_u.size.times do |i|
        u = @mesh_u[i]
        v = @mesh_v[i]
        if preset.tex_wrap
          u = u - u.floor
          v = v - v.floor
        else
          u = u.clamp(0.0_f32, 1.0_f32)
          v = v.clamp(0.0_f32, 1.0_f32)
        end
        uv_arr << u << v
      end
      warp_mesh = Garnet::Graphics::Mesh.new(
        @gpu_warp_positions.not_nil!,
        Garnet::Graphics::Stream(Float32).new(uv_arr),
        @gpu_warp_indices.not_nil!,
      )
      temp_meshes << warp_mesh
      warp_mat = Garnet::Graphics::Material.new(
        Garnet::Graphics::TextureRegion.new(prev),
        @gpu_linear_sampler,
        tint: Garnet::Color.new(pf_decay, pf_decay, pf_decay, 1.0_f32),
      )
      draws << Garnet::Graphics::Draw.new(warp_mesh, warp_mat, proj, Garnet::Graphics::DirectBlend::SourceOver, transient: true)
    end

    private def ensure_gpu_noise_texture! : Garnet::Graphics::Texture
      @gpu_noise_tex ||= Garnet::Graphics::Texture.new(
        Garnet::Graphics::Image.new(
          Shader::NOISE_SIZE,
          Shader::NOISE_SIZE,
          Shader.noise_bytes,
          color_space: Garnet::Graphics::ColorSpace::Linear,
        )
      )
    end

    private def ensure_gpu_comp_texture!(renderer : Garnet::Graphics::DrawingRenderer, w : Int32, h : Int32) : Garnet::Graphics::Texture
      @gpu_comp_tex ||= begin
        target = Garnet::Graphics::RenderTarget.new(w, h)
        bg = [Garnet::Graphics::Draw.new(
          Garnet::Graphics::Drawing::QUAD,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white), tint: Garnet::Color::BLACK),
          Garnet::Math::Mat4.identity.translate(-1_f32, 1_f32).scale(2_f32, -2_f32),
        )]
        renderer.render(bg, target)
      end
    end

    private def alloc_gpu_blank_texture(renderer : Garnet::Graphics::DrawingRenderer, w : Int32, h : Int32) : Garnet::Graphics::Texture
      target = Garnet::Graphics::RenderTarget.new(w, h)
      bg = [Garnet::Graphics::Draw.new(
        Garnet::Graphics::Drawing::QUAD,
        Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white), tint: Garnet::Color::BLACK),
        Garnet::Math::Mat4.identity.translate(-1_f32, 1_f32).scale(2_f32, -2_f32),
      )]
      renderer.render(bg, target)
    end

    # Builds the GPU blur pyramid (`blur1` half-res, `blur2` quarter-res, `blur3` eighth-res)
    # via 9-tap Gaussian downsample passes and packs all three into `@gpu_blur_atlas` (slot 1).
    private def update_gpu_blur_atlas(
      renderer : Garnet::Graphics::DrawingRenderer,
      src : Garnet::Graphics::Texture,
      w : Int32,
      h : Int32,
      need1 : Bool,
      need2 : Bool,
      need3 : Bool,
    ) : Garnet::Graphics::Texture
      b1_w = {w // 2, 16}.max
      b1_h = {h // 2, 16}.max
      b2_w = {w // 4, 8}.max
      b2_h = {h // 4, 8}.max
      b3_w = {w // 8, 4}.max
      b3_h = {h // 8, 4}.max

      b1 = @gpu_blur_1 ||= alloc_gpu_blank_texture(renderer, b1_w, b1_h)
      b2 = @gpu_blur_2 ||= alloc_gpu_blank_texture(renderer, b2_w, b2_h)
      b3 = @gpu_blur_3 ||= alloc_gpu_blank_texture(renderer, b3_w, b3_h)
      atlas = @gpu_blur_atlas ||= alloc_gpu_blank_texture(renderer, b1_w * 2, b1_h)

      run_gpu_blur_downsample(renderer, src, b1, w, h, b1_w, b1_h)
      if need2 || need3
        run_gpu_blur_downsample(renderer, b1, b2, b1_w, b1_h, b2_w, b2_h)
      end
      if need3
        run_gpu_blur_downsample(renderer, b2, b3, b2_w, b2_h, b3_w, b3_h)
      end

      # Pack blur1 [0..b1_w, 0..b1_h], blur2 [b1_w..b1_w+b2_w, 0..b2_h], blur3 [b1_w..b1_w+b3_w, b2_h..b2_h+b3_h]
      ops = [] of Garnet::Graphics::DrawingOp
      d1 = Garnet::Graphics::Draw.new(
        Garnet::Graphics::Drawing::QUAD,
        Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(b1), @gpu_linear_sampler),
        Garnet::Math::Mat4.identity.scale(b1_w.to_f32, b1_h.to_f32),
        Garnet::Graphics::DirectBlend::SourceOver,
        transient: true,
      )
      ops << Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(d1))

      if need2 || need3
        d2 = Garnet::Graphics::Draw.new(
          Garnet::Graphics::Drawing::QUAD,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(b2), @gpu_linear_sampler),
          Garnet::Math::Mat4.identity.translate(b1_w.to_f32, 0_f32).scale(b2_w.to_f32, b2_h.to_f32),
          Garnet::Graphics::DirectBlend::SourceOver,
          transient: true,
        )
        ops << Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(d2))
      end

      if need3
        d3 = Garnet::Graphics::Draw.new(
          Garnet::Graphics::Drawing::QUAD,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(b3), @gpu_linear_sampler),
          Garnet::Math::Mat4.identity.translate(b1_w.to_f32, b2_h.to_f32).scale(b3_w.to_f32, b3_h.to_f32),
          Garnet::Graphics::DirectBlend::SourceOver,
          transient: true,
        )
        ops << Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(d3))
      end

      renderer.render_into_texture(Garnet::Graphics::Drawing.adopt(ops), atlas, samples: 1)
      atlas
    end

    private def run_gpu_blur_downsample(
      renderer : Garnet::Graphics::DrawingRenderer,
      src : Garnet::Graphics::Texture,
      dst : Garnet::Graphics::Texture,
      src_w : Int32,
      src_h : Int32,
      dst_w : Int32,
      dst_h : Int32,
    ) : Nil
      IO::ByteFormat::LittleEndian.encode(1.5_f32 / {src_w, 1}.max.to_f32, @gpu_blur_param_bytes[0, 4])
      IO::ByteFormat::LittleEndian.encode(1.5_f32 / {src_h, 1}.max.to_f32, @gpu_blur_param_bytes[4, 4])
      IO::ByteFormat::LittleEndian.encode(0.0_f32, @gpu_blur_param_bytes[8, 4])
      IO::ByteFormat::LittleEndian.encode(0.0_f32, @gpu_blur_param_bytes[12, 4])
      params = Garnet::Graphics::ShaderParameters.new(BlurParamSlice.new(@gpu_blur_param_bytes))
      pass = Garnet::Graphics::CanvasShaderPass.new(GpuShader.blur_downsample_fragment, params)
      mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(src), @gpu_linear_sampler, effect: pass)
      draw = Garnet::Graphics::Draw.new(
        Garnet::Graphics::Drawing::QUAD,
        mat,
        Garnet::Math::Mat4.identity.scale(dst_w.to_f32, dst_h.to_f32),
        Garnet::Graphics::DirectBlend::SourceOver,
        transient: true,
      )
      ops = [Garnet::Graphics::PrimitiveOp.new(Garnet::Graphics::MeshPrimitive.new(draw)).as(Garnet::Graphics::DrawingOp)]
      renderer.render_into_texture(Garnet::Graphics::Drawing.adopt(ops), dst, samples: 1)
    end

    private record BlurParamSlice, bytes : Bytes

    private def pack_gpu_shader_params(
      preset : Preset,
      fps : Float64,
      raw_bass : Float64,
      raw_mid : Float64,
      raw_treb : Float64,
      aspect_x : Float64,
      aspect_y : Float64,
      w : Int32,
      h : Int32,
      pf_decay : Float32,
      *,
      is_warp : Bool,
    ) : Garnet::Graphics::ShaderParameters
      t = @time.to_f32
      32.times { |i| @gpu_q_buf[i] = @ctx.get(@q_slots[i]).to_f32 }
      @gpu_uniform_packer.pack(
        time: t,
        frame: @frame_count.to_f32,
        fps: fps.to_f32,
        progress: (@preset_time / @cycle_interval).clamp(0.0, 1.0).to_f32,
        bass: raw_bass.to_f32,
        mid: raw_mid.to_f32,
        treb: raw_treb.to_f32,
        bass_att: @bass_avg.to_f32,
        mid_att: @mid_avg.to_f32,
        treb_att: @treb_avg.to_f32,
        aspect_x: aspect_x.to_f32,
        aspect_y: aspect_y.to_f32,
        width: w.to_f32,
        height: h.to_f32,
        roam_cos: {
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.31_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.43_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.57_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.71_f32),
        },
        roam_sin: {
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.31_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.43_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.57_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.71_f32),
        },
        slow_roam_cos: {
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.07_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.11_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.13_f32),
          0.5_f32 + 0.5_f32 * Math.cos(t * 0.17_f32),
        },
        slow_roam_sin: {
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.07_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.11_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.13_f32),
          0.5_f32 + 0.5_f32 * Math.sin(t * 0.17_f32),
        },
        hue_shader: {1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32},
        rand_frame: @rand_frame,
        rand_preset: @rand_preset,
        q: @gpu_q_buf,
        tex_wrap: preset.tex_wrap,
        decay: pf_decay,
        is_warp: is_warp,
      )
    end

    private def seed_frame_context(
      preset : Preset,
      fps : Float64,
      raw_bass : Float64,
      raw_mid : Float64,
      raw_treb : Float64,
      aspect_x : Float64,
      aspect_y : Float64,
    ) : Nil
      @ctx.set(@s_time, @time)
      @ctx.set(@s_frame, @frame_count.to_f64)
      @ctx.set(@s_fps, fps)
      @ctx.set(@s_progress, (@preset_time / @cycle_interval).clamp(0.0, 1.0))
      @ctx.set(@s_bass, raw_bass)
      @ctx.set(@s_mid, raw_mid)
      @ctx.set(@s_treb, raw_treb)
      @ctx.set(@s_bass_att, @bass_avg)
      @ctx.set(@s_mid_att, @mid_avg)
      @ctx.set(@s_treb_att, @treb_avg)
      @ctx.set(@s_meshx, MESH_X.to_f64)
      @ctx.set(@s_meshy, MESH_Y.to_f64)
      @ctx.set(@s_aspectx, aspect_x)
      @ctx.set(@s_aspecty, aspect_y)

      @ctx.set(@s_zoom, preset.zoom)
      @ctx.set(@s_zoomexp, preset.zoomexp)
      @ctx.set(@s_rot, preset.rot)
      @ctx.set(@s_cx, preset.cx)
      @ctx.set(@s_cy, preset.cy)
      @ctx.set(@s_dx, preset.dx)
      @ctx.set(@s_dy, preset.dy)
      @ctx.set(@s_sx, preset.sx)
      @ctx.set(@s_sy, preset.sy)
      @ctx.set(@s_warp, preset.warp)
      @ctx.set(@s_decay, preset.decay)

      @ctx.set(@s_wave_r, preset.wave_r)
      @ctx.set(@s_wave_g, preset.wave_g)
      @ctx.set(@s_wave_b, preset.wave_b)
      @ctx.set(@s_wave_a, preset.wave_alpha)
      @ctx.set(@s_wave_x, preset.wave_x)
      @ctx.set(@s_wave_y, preset.wave_y)
      @ctx.set(@s_wave_mode, preset.wave_mode.to_f64)

      @ctx.set(@s_ob_size, preset.ob_size)
      @ctx.set(@s_ob_r, preset.ob_r)
      @ctx.set(@s_ob_g, preset.ob_g)
      @ctx.set(@s_ob_b, preset.ob_b)
      @ctx.set(@s_ob_a, preset.ob_a)
      @ctx.set(@s_ib_size, preset.ib_size)
      @ctx.set(@s_ib_r, preset.ib_r)
      @ctx.set(@s_ib_g, preset.ib_g)
      @ctx.set(@s_ib_b, preset.ib_b)
      @ctx.set(@s_ib_a, preset.ib_a)

      32.times { |i| @ctx.set(@q_slots[i], @q_init[i]) }
    end

    private def ensure_gpu_warp_topology! : Nil
      return if @gpu_warp_positions && @gpu_warp_indices

      cols = MESH_X + 1
      rows = MESH_Y + 1
      pos = Array(Float32).new(cols * rows * 2)
      rows.times do |gy|
        y = gy.to_f32 / MESH_Y.to_f32
        cols.times do |gx|
          x = gx.to_f32 / MESH_X.to_f32
          pos << x << y
        end
      end

      indices = Array(UInt32).new(MESH_X * MESH_Y * 6)
      MESH_Y.times do |gy|
        row0 = (gy * cols).to_u32
        row1 = ((gy + 1) * cols).to_u32
        MESH_X.times do |gx|
          i00 = row0 + gx.to_u32
          i10 = i00 + 1_u32
          i01 = row1 + gx.to_u32
          i11 = i01 + 1_u32
          indices << i00 << i10 << i11
          indices << i00 << i11 << i01
        end
      end

      @gpu_warp_positions = Garnet::Graphics::Stream(Float32).new(pos)
      @gpu_warp_indices = Garnet::Graphics::Stream(UInt32).new(indices)
    end

    private def pack_rgba(r : Float64, g : Float64, b : Float64, a : Float64) : UInt32
      rb = (r.clamp(0.0, 1.0) * 255.0).round.to_u32
      gb = (g.clamp(0.0, 1.0) * 255.0).round.to_u32
      bb = (b.clamp(0.0, 1.0) * 255.0).round.to_u32
      ab = (a.clamp(0.0, 1.0) * 255.0).round.to_u32
      (rb << 24) | (gb << 16) | (bb << 8) | ab
    end

    private def append_gpu_border(
      draws : Array(Garnet::Graphics::Draw),
      proj : Garnet::Math::Mat4,
      size : Float64,
      r : Float64,
      g : Float64,
      b : Float64,
      a : Float64,
      *,
      inset : Float32,
    ) : Nil
      return if size <= 0.0005 || a <= 0.005
      t = size.clamp(0.0, 0.25).to_f32 * 0.5_f32
      return if t <= 0.0002_f32

      mat = Garnet::Graphics::Material.new(
        Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white),
        tint: Garnet::Color.new(r.clamp(0.0, 1.0).to_f32, g.clamp(0.0, 1.0).to_f32, b.clamp(0.0, 1.0).to_f32, a.clamp(0.0, 1.0).to_f32),
      )
      span = 1.0_f32 - inset * 2.0_f32
      return if span <= 0_f32
      # Top, Bottom, Left, Right strips
      draws << Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, mat, proj * Garnet::Math::Mat4.identity.translate(inset, inset).scale(span, t))
      draws << Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, mat, proj * Garnet::Math::Mat4.identity.translate(inset, 1.0_f32 - inset - t).scale(span, t))
      draws << Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, mat, proj * Garnet::Math::Mat4.identity.translate(inset, inset + t).scale(t, {span - t * 2.0_f32, 0.0001_f32}.max))
      draws << Garnet::Graphics::Draw.new(Garnet::Graphics::Drawing::QUAD, mat, proj * Garnet::Math::Mat4.identity.translate(1.0_f32 - inset - t, inset + t).scale(t, {span - t * 2.0_f32, 0.0001_f32}.max))
    end

    private def append_gpu_custom_shapes(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      temp_textures : Array(Garnet::Graphics::Texture),
      proj : Garnet::Math::Mat4,
      preset : Preset,
      aspect_y : Float64,
      height : Int32,
    ) : Nil
      white_mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white))
      inv_h = 1.0_f32 / {height.to_f32, 1_f32}.max
      aspect_f = aspect_y.to_f32

      # Batch all custom shape fills and borders across all 4 shapes & all instances
      # into at most 2 meshes (SourceOver + Additive), avoiding per-instance GPU
      # VertexTint texture allocations (which previously caused thousands of
      # Metal::Device#new_texture calls/sec on instanced presets).
      fill_pos_over = [] of Float32
      fill_uvs_over = [] of Float32
      fill_cols_over = [] of UInt32
      fill_idx_over = [] of UInt32

      fill_pos_add = [] of Float32
      fill_uvs_add = [] of Float32
      fill_cols_add = [] of UInt32
      fill_idx_add = [] of UInt32

      4.times do |idx|
        s = preset.custom_shapes[idx]
        next unless s.enabled
        pf = @shape_pfs[idx]

        s.num_inst.times do |inst|
          8.times { |t| @ctx.set(@t_slots[t], @shape_t_inits[idx][t]) }
          @ctx.set(@s_instance, inst.to_f64)
          @ctx.set(@s_num_inst, s.num_inst.to_f64)
          @ctx.set(@s_sides, s.sides.to_f64)
          @ctx.set(@s_additive, s.additive ? 1.0 : 0.0)
          @ctx.set(@s_thick, s.thick_outline ? 1.0 : 0.0)
          @ctx.set(@s_x, s.x)
          @ctx.set(@s_y, s.y)
          @ctx.set(@s_rad, s.rad)
          @ctx.set(@s_ang, s.ang)
          @ctx.set(@s_r, s.r); @ctx.set(@s_g, s.g); @ctx.set(@s_b, s.b); @ctx.set(@s_a, s.a)
          @ctx.set(@s_r2, s.r2); @ctx.set(@s_g2, s.g2); @ctx.set(@s_b2, s.b2); @ctx.set(@s_a2, s.a2)
          @ctx.set(@s_border_r, s.border_r); @ctx.set(@s_border_g, s.border_g)
          @ctx.set(@s_border_b, s.border_b); @ctx.set(@s_border_a, s.border_a)

          pf.run(@ctx) unless pf.empty?

          sides = @ctx.get(@s_sides).round.to_i.clamp(3, 64)
          additive = @ctx.get(@s_additive) >= 0.5
          thick = @ctx.get(@s_thick) >= 0.5
          cx = @ctx.get(@s_x).to_f32
          cy = (1.0 - @ctx.get(@s_y)).to_f32
          rad_y = @ctx.get(@s_rad).clamp(0.0, 2.0).to_f32 * 0.5_f32
          rad_x = (rad_y * aspect_y).to_f32
          ang0 = @ctx.get(@s_ang)

          a1 = @ctx.get(@s_a).clamp(0.0, 1.0)
          a2 = @ctx.get(@s_a2).clamp(0.0, 1.0)

          pos = additive ? fill_pos_add : fill_pos_over
          uvs = additive ? fill_uvs_add : fill_uvs_over
          cols = additive ? fill_cols_add : fill_cols_over
          indices = additive ? fill_idx_add : fill_idx_over

          if rad_y > 0.001_f32 && (a1 > 0.005 || a2 > 0.005)
            vbase = cols.size.to_u32
            c_center = pack_rgba(@ctx.get(@s_r), @ctx.get(@s_g), @ctx.get(@s_b), a1)
            c_edge = pack_rgba(@ctx.get(@s_r2), @ctx.get(@s_g2), @ctx.get(@s_b2), a2)

            pos << cx << cy
            uvs << 0.5_f32 << 0.5_f32
            cols << c_center

            step = (Math::PI * 2.0) / sides.to_f64
            sides.times do |k|
              theta = ang0 + k * step
              vx = cx + Math.cos(theta).to_f32 * rad_x
              vy = cy + Math.sin(theta).to_f32 * rad_y
              pos << vx << vy
              uvs << 0.5_f32 << 0.5_f32
              cols << c_edge
              v_cur = vbase + (k + 1).to_u32
              v_nxt = vbase + (k + 1 == sides ? 1 : k + 2).to_u32
              indices << vbase << v_cur << v_nxt
            end
          end

          ba = @ctx.get(@s_border_a).clamp(0.0, 1.0)
          if rad_y > 0.001_f32 && ba > 0.005
            bc = pack_rgba(@ctx.get(@s_border_r), @ctx.get(@s_border_g), @ctx.get(@s_border_b), ba)
            hw = (thick ? 2.5_f32 : 1.25_f32) * inv_h
            step = (Math::PI * 2.0) / sides.to_f64
            sides.times do |k|
              t0 = ang0 + k * step
              t1 = ang0 + ((k + 1) % sides) * step
              x0 = cx + Math.cos(t0).to_f32 * rad_x
              y0 = cy + Math.sin(t0).to_f32 * rad_y
              x1 = cx + Math.cos(t1).to_f32 * rad_x
              y1 = cy + Math.sin(t1).to_f32 * rad_y
              dx = (x1 - x0) / {aspect_f, 0.01_f32}.max
              dy = y1 - y0
              len = Math.sqrt(dx * dx + dy * dy)
              next if len < 1e-6_f32 || len > 1.5_f32
              nx = (-dy / len) * hw * aspect_f
              ny = (dx / len) * hw
              vbase = cols.size.to_u32
              pos << (x0 + nx) << (y0 + ny) << (x0 - nx) << (y0 - ny) << (x1 + nx) << (y1 + ny) << (x1 - nx) << (y1 - ny)
              8.times { uvs << 0.5_f32 }
              4.times { cols << bc }
              indices << vbase << (vbase + 1_u32) << (vbase + 2_u32)
              indices << (vbase + 1_u32) << (vbase + 3_u32) << (vbase + 2_u32)
            end
          end
        end
      end

      emit_batched_colored_mesh(draws, temp_meshes, temp_textures, white_mat, proj,
        fill_pos_over, fill_uvs_over, fill_cols_over, fill_idx_over, Garnet::Graphics::DirectBlend::SourceOver)
      emit_batched_colored_mesh(draws, temp_meshes, temp_textures, white_mat, proj,
        fill_pos_add, fill_uvs_add, fill_cols_add, fill_idx_add, Garnet::Graphics::DirectBlend::Additive)
    end

    private def emit_batched_colored_mesh(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      temp_textures : Array(Garnet::Graphics::Texture),
      white_mat : Garnet::Graphics::Material,
      proj : Garnet::Math::Mat4,
      pos : Array(Float32),
      uvs : Array(Float32),
      cols : Array(UInt32),
      indices : Array(UInt32),
      blend : Garnet::Graphics::DirectBlend,
    ) : Nil
      return if indices.empty?

      first_col = cols[0]
      uniform_color = cols.all? { |c| c == first_col }
      if uniform_color
        mesh = Garnet::Graphics::Mesh.new(
          Garnet::Graphics::Stream(Float32).new(pos),
          Garnet::Graphics::Stream(Float32).new(uvs),
          Garnet::Graphics::Stream(UInt32).new(indices),
        )
        tint = Garnet::Color.new(
          ((first_col >> 24) & 255).to_f32 / 255.0_f32,
          ((first_col >> 16) & 255).to_f32 / 255.0_f32,
          ((first_col >> 8) & 255).to_f32 / 255.0_f32,
          (first_col & 255).to_f32 / 255.0_f32,
        )
        mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white), tint: tint)
      else
        vt = Garnet::Graphics::VertexTint.new(cols)
        temp_textures << vt.texture
        mesh = Garnet::Graphics::Mesh.new(
          Garnet::Graphics::Stream(Float32).new(pos),
          Garnet::Graphics::Stream(Float32).new(uvs),
          Garnet::Graphics::Stream(UInt32).new(indices),
          vt,
        )
        mat = white_mat
      end
      temp_meshes << mesh
      draws << Garnet::Graphics::Draw.new(mesh, mat, proj, blend, transient: true)
    end

    private def append_gpu_custom_waves(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      temp_textures : Array(Garnet::Graphics::Texture),
      proj : Garnet::Math::Mat4,
      preset : Preset,
      analyzer : AudioAnalyzer,
      width : Int32,
      height : Int32,
    ) : Nil
      aspect_y = (width >= height ? height.to_f32 / width.to_f32 : 1.0_f32)
      4.times do |idx|
        w = preset.custom_waves[idx]
        next unless w.enabled
        pf = @wave_pfs[idx]
        pp = @wave_pps[idx]

        8.times { |t| @ctx.set(@t_slots[t], @wave_t_inits[idx][t]) }
        @ctx.set(@s_r, w.r); @ctx.set(@s_g, w.g); @ctx.set(@s_b, w.b); @ctx.set(@s_a, w.a)
        pf.run(@ctx) unless pf.empty?

        base_r = @ctx.get(@s_r); base_g = @ctx.get(@s_g); base_b = @ctx.get(@s_b); base_a = @ctx.get(@s_a)
        samples = w.samples.clamp(8, 512)
        inv_s = 1.0 / {samples - 1, 1}.max.to_f64
        pts = Array(Tuple(Float32, Float32, UInt32)).new(samples)

        samples.times do |i|
          frac = i.to_f64 * inv_s
          v1, v2 = if w.spectrum
                     b_idx = (frac * (AudioAnalyzer::NUM_BANDS - 1)).to_i.clamp(0, AudioAnalyzer::NUM_BANDS - 1)
                     val = analyzer.bands[b_idx].to_f64 * w.scaling
                     {val, val}
                   else
                     w_idx = (frac * (AudioAnalyzer::FFT_SIZE - 1)).to_i.clamp(0, AudioAnalyzer::FFT_SIZE - 1)
                     {analyzer.wave_l[w_idx].to_f64 * w.scaling, analyzer.wave_r[w_idx].to_f64 * w.scaling}
                   end

          @ctx.set(@s_sample, frac)
          @ctx.set(@s_value1, v1)
          @ctx.set(@s_value2, v2)
          @ctx.set(@s_x, frac)
          @ctx.set(@s_y, 0.5 + v1 * 0.25)
          @ctx.set(@s_r, base_r); @ctx.set(@s_g, base_g); @ctx.set(@s_b, base_b); @ctx.set(@s_a, base_a)

          pp.run(@ctx) unless pp.empty?

          px = @ctx.get(@s_x).to_f32
          py = (1.0 - @ctx.get(@s_y)).to_f32
          next unless px.finite? && py.finite?
          col = pack_rgba(@ctx.get(@s_r), @ctx.get(@s_g), @ctx.get(@s_b), @ctx.get(@s_a))
          pts << {px, py, col}
        end

        blend = w.additive ? Garnet::Graphics::DirectBlend::Additive : Garnet::Graphics::DirectBlend::SourceOver
        hw = (w.draw_thick ? 2.6_f32 : 1.3_f32) / {height.to_f32, 1_f32}.max
        append_gpu_ribbon(draws, temp_meshes, temp_textures, proj, pts, hw, aspect_y, blend)
      end
    end

    private def append_gpu_builtin_wave(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      temp_textures : Array(Garnet::Graphics::Texture),
      proj : Garnet::Math::Mat4,
      preset : Preset,
      analyzer : AudioAnalyzer,
      width : Int32,
      height : Int32,
    ) : Nil
      wa = @ctx.get(@s_wave_a).clamp(0.0, 1.0)
      if preset.mod_wave_alpha_by_volume
        vol = analyzer.energy.to_f64 * 2.0
        span = preset.mod_wave_alpha_end - preset.mod_wave_alpha_start
        wa *= ((vol - preset.mod_wave_alpha_start) / span).clamp(0.0, 1.0) if span.abs > 1e-4
      end
      return if wa <= 0.005

      wr = @ctx.get(@s_wave_r).clamp(0.0, 1.0)
      wg = @ctx.get(@s_wave_g).clamp(0.0, 1.0)
      wb = @ctx.get(@s_wave_b).clamp(0.0, 1.0)
      if preset.maximize_wave_color
        mx = {wr, wg, wb}.max
        if mx > 0.01
          wr /= mx; wg /= mx; wb /= mx
        end
      end
      col = pack_rgba(wr, wg, wb, wa)

      wx_c = @ctx.get(@s_wave_x)
      wy_c = 1.0 - @ctx.get(@s_wave_y)
      scale = preset.wave_scale
      mode = @ctx.get(@s_wave_mode).round.to_i % 8
      aspect_y = width >= height ? height.to_f64 / width.to_f64 : 1.0
      steps = 256
      pts = Array(Tuple(Float32, Float32, UInt32)).new(steps)

      steps.times do |i|
        frac = i.to_f64 / (steps - 1).to_f64
        widx = (i * (AudioAnalyzer::FFT_SIZE // steps)) & (AudioAnalyzer::FFT_SIZE - 1)
        s1 = analyzer.wave_l[widx].to_f64 * scale
        s2 = analyzer.wave_r[widx].to_f64 * scale

        px, py = case mode
                 when 0
                   ang = frac * Math::PI * 2.0
                   rad = 0.24 + 0.16 * s1
                   {wx_c + Math.cos(ang) * rad * aspect_y, wy_c + Math.sin(ang) * rad}
                 when 1
                   {wx_c + s1 * 0.38 * aspect_y, wy_c + s2 * 0.38}
                 when 2, 3
                   ang = frac * Math::PI * 2.0 + @time * 0.6
                   rad = 0.04 + 0.34 * s1.abs
                   {wx_c + Math.cos(ang) * rad * aspect_y, wy_c + Math.sin(ang) * rad}
                 when 5
                   ang = frac * Math::PI * 4.0 + @time * 0.5
                   rad = 0.18 + 0.14 * Math.sin(ang * 2.0) + 0.14 * s1
                   {wx_c + Math.cos(ang) * rad * aspect_y, wy_c + Math.sin(ang) * rad}
                 when 4, 7
                   {frac, wy_c + s1 * 0.22 - 0.08}
                 else
                   {frac, wy_c + s1 * 0.25}
                 end

        pts << {px.to_f32, py.to_f32, col}
      end

      blend = preset.additive_waves ? Garnet::Graphics::DirectBlend::Additive : Garnet::Graphics::DirectBlend::SourceOver
      hw = (preset.wave_thick ? 2.6_f32 : 1.3_f32) / {height.to_f32, 1_f32}.max
      append_gpu_ribbon(draws, temp_meshes, temp_textures, proj, pts, hw, aspect_y.to_f32, blend)
    end

    # Builds a single batched GPU triangle-ribbon mesh for a polyline of `(x, y, rgba)` points.
    # When all vertices share the same color, uses `Material(tint:)` with zero `VertexTint` texture allocation.
    private def append_gpu_ribbon(
      draws : Array(Garnet::Graphics::Draw),
      temp_meshes : Array(Garnet::Graphics::Mesh),
      temp_textures : Array(Garnet::Graphics::Texture),
      proj : Garnet::Math::Mat4,
      pts : Array(Tuple(Float32, Float32, UInt32)),
      half_width_y : Float32,
      aspect_y : Float32,
      blend : Garnet::Graphics::DirectBlend,
    ) : Nil
      segs = pts.size - 1
      return if segs <= 0

      first_col = pts[0][2]
      uniform_color = pts.all? { |p| p[2] == first_col }

      pos = Array(Float32).new(segs * 8)
      uvs = Array(Float32).new(segs * 8)
      cols = uniform_color ? nil : Array(UInt32).new(segs * 4)
      indices = Array(UInt32).new(segs * 6)
      vbase = 0_u32

      segs.times do |i|
        x0, y0, c0 = pts[i]
        x1, y1, c1 = pts[i + 1]
        dx = (x1 - x0) / {aspect_y, 0.01_f32}.max
        dy = y1 - y0
        len = Math.sqrt(dx * dx + dy * dy)
        next if len < 1e-6_f32 || len > 1.5_f32

        nx = (-dy / len) * half_width_y * aspect_y
        ny = (dx / len) * half_width_y

        pos << (x0 + nx) << (y0 + ny)
        pos << (x0 - nx) << (y0 - ny)
        pos << (x1 + nx) << (y1 + ny)
        pos << (x1 - nx) << (y1 - ny)

        8.times { uvs << 0.5_f32 }
        if c = cols
          c << c0 << c0 << c1 << c1
        end

        indices << vbase << (vbase + 1_u32) << (vbase + 2_u32)
        indices << (vbase + 1_u32) << (vbase + 3_u32) << (vbase + 2_u32)
        vbase += 4_u32
      end

      return if indices.empty?

      if c = cols
        vt = Garnet::Graphics::VertexTint.new(c)
        temp_textures << vt.texture
        mesh = Garnet::Graphics::Mesh.new(
          Garnet::Graphics::Stream(Float32).new(pos),
          Garnet::Graphics::Stream(Float32).new(uvs),
          Garnet::Graphics::Stream(UInt32).new(indices),
          vt,
        )
        mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white))
      else
        mesh = Garnet::Graphics::Mesh.new(
          Garnet::Graphics::Stream(Float32).new(pos),
          Garnet::Graphics::Stream(Float32).new(uvs),
          Garnet::Graphics::Stream(UInt32).new(indices),
        )
        tint = Garnet::Color.new(
          ((first_col >> 24) & 255).to_f32 / 255.0_f32,
          ((first_col >> 16) & 255).to_f32 / 255.0_f32,
          ((first_col >> 8) & 255).to_f32 / 255.0_f32,
          (first_col & 255).to_f32 / 255.0_f32,
        )
        mat = Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(Garnet::Graphics::Drawing.white), tint: tint)
      end

      temp_meshes << mesh
      draws << Garnet::Graphics::Draw.new(mesh, mat, proj, blend, transient: true)
    end
  end
end
