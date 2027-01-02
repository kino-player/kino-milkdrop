require "garnet-graphics"
require "./analyzer"
require "./eel"
require "./shader"
require "./gpu_shader"
require "./preset"

module Milkdrop
  # Generic MilkDrop `.milk` preset renderer producing a live
  # `Garnet::Graphics::StreamingTexture` / `Garnet::Graphics::Material`.
  #
  # Executes compiled EEL2 `per_frame`, `per_pixel`, custom-wave, and custom-shape
  # equations each frame over a 32x24 warp mesh with bilinear feedback sampling,
  # video echo, borders, built-in waveforms, and post-processing.
  class Visualizer
    MESH_X = 32
    MESH_Y = 24

    getter width : Int32
    getter height : Int32
    getter presets : Array(Preset)
    getter preset_index : Int32 = 0
    getter streaming_texture : Garnet::Graphics::StreamingTexture
    getter material : Garnet::Graphics::Material
    property? auto_cycle : Bool
    property cycle_interval : Float64 = 24.0

    # Compiled state for the currently active preset
    @ctx = EEL::Context.new
    @pf_init = EEL::Program.new([] of EEL::Inst)
    @pf_prog = EEL::Program.new([] of EEL::Inst)
    @pp_prog = EEL::Program.new([] of EEL::Inst)
    @wave_inits : Array(EEL::Program) = Array.new(4) { EEL::Program.new([] of EEL::Inst) }
    @wave_pfs : Array(EEL::Program) = Array.new(4) { EEL::Program.new([] of EEL::Inst) }
    @wave_pps : Array(EEL::Program) = Array.new(4) { EEL::Program.new([] of EEL::Inst) }
    @shape_inits : Array(EEL::Program) = Array.new(4) { EEL::Program.new([] of EEL::Inst) }
    @shape_pfs : Array(EEL::Program) = Array.new(4) { EEL::Program.new([] of EEL::Inst) }
    @warp_shader : Shader::Program = Shader.compile("")
    @comp_shader : Shader::Program = Shader.compile("")
    @cpu_shaders_compiled : Bool = false
    @gpu_warp_shader : GpuShader::Compiled? = nil
    @gpu_comp_shader : GpuShader::Compiled? = nil
    @gpu_prewarmed_next_idx : Int32 = -1
    @gpu_warp_failed : Bool = false
    @gpu_comp_failed : Bool = false
    @shader_rng = Random.new(0x1337_5EED_u64)
    @rand_preset : Tuple(Float32, Float32, Float32, Float32) = {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32}
    @rand_frame : Tuple(Float32, Float32, Float32, Float32) = {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32}

    # Pre-resolved EEL variable slot IDs (zero hash lookups per frame)
    @s_time = 0; @s_frame = 0; @s_fps = 0; @s_progress = 0
    @s_bass = 0; @s_mid = 0; @s_treb = 0
    @s_bass_att = 0; @s_mid_att = 0; @s_treb_att = 0
    @s_meshx = 0; @s_meshy = 0; @s_aspectx = 0; @s_aspecty = 0
    @s_zoom = 0; @s_zoomexp = 0; @s_rot = 0
    @s_cx = 0; @s_cy = 0; @s_dx = 0; @s_dy = 0; @s_sx = 0; @s_sy = 0
    @s_warp = 0; @s_decay = 0
    @s_wave_r = 0; @s_wave_g = 0; @s_wave_b = 0; @s_wave_a = 0
    @s_wave_x = 0; @s_wave_y = 0; @s_wave_mode = 0
    @s_ob_size = 0; @s_ob_r = 0; @s_ob_g = 0; @s_ob_b = 0; @s_ob_a = 0
    @s_ib_size = 0; @s_ib_r = 0; @s_ib_g = 0; @s_ib_b = 0; @s_ib_a = 0
    @s_x = 0; @s_y = 0; @s_rad = 0; @s_ang = 0
    @s_r = 0; @s_g = 0; @s_b = 0; @s_a = 0
    @s_r2 = 0; @s_g2 = 0; @s_b2 = 0; @s_a2 = 0
    @s_border_r = 0; @s_border_g = 0; @s_border_b = 0; @s_border_a = 0
    @s_sides = 0; @s_additive = 0; @s_thick = 0; @s_instance = 0; @s_num_inst = 0
    @s_sample = 0; @s_value1 = 0; @s_value2 = 0
    @q_slots = Slice(Int32).new(32, 0)
    @t_slots = Slice(Int32).new(8, 0)
    @q_init = Slice(Float64).new(32, 0.0)
    @wave_t_inits : Array(Slice(Float64)) = Array.new(4) { Slice(Float64).new(8, 0.0) }
    @shape_t_inits : Array(Slice(Float64)) = Array.new(4) { Slice(Float64).new(8, 0.0) }

    # Warp mesh UV coordinates: (MESH_X + 1) * (MESH_Y + 1)
    @mesh_u : Slice(Float32)
    @mesh_v : Slice(Float32)

    # Double-buffered RGBA8 framebuffers + optional composite shader output
    @front : Bytes
    @back : Bytes
    @comp_out : Bytes

    # Playback / audio attenuation state
    @time : Float64 = 0.0
    @preset_time : Float64 = 0.0
    @frame_count : Int64 = 0
    @bass_avg : Float64 = 1.0
    @mid_avg : Float64 = 1.0
    @treb_avg : Float64 = 1.0

    def initialize(
      @width : Int32 = 480,
      @height : Int32 = 270,
      *,
      presets : Array(Preset)? = nil,
      preset : Preset? = nil,
      @auto_cycle : Bool = true,
    )
      @presets = if p = preset
                   [p]
                 elsif list = presets
                   list.empty? ? Preset.builtins : list.dup
                 else
                   Preset.builtins
                 end

      @front = Bytes.new(@width * @height * 4, 0_u8)
      @back = Bytes.new(@width * @height * 4, 0_u8)
      @comp_out = Bytes.new(@width * @height * 4, 0_u8)
      @mesh_u = Slice(Float32).new((MESH_X + 1) * (MESH_Y + 1), 0.0_f32)
      @mesh_v = Slice(Float32).new((MESH_X + 1) * (MESH_Y + 1), 0.0_f32)

      @streaming_texture = Garnet::Graphics::StreamingTexture.new(
        @width,
        @height,
        format: Garnet::Graphics::ColorFormat::RGBA8,
      )
      linear = Garnet::Graphics::Sampler.new(Garnet::Graphics::Filter::Linear)
      @material = Garnet::Graphics::Material.new(@streaming_texture.region, linear)

      compile_active_preset!
    end

    def texture : Garnet::Graphics::Texture
      @streaming_texture.texture
    end

    def region : Garnet::Graphics::TextureRegion
      @streaming_texture.region
    end

    def pixels : Bytes
      @comp_shader.empty? ? @front : @comp_out
    end

    # Resizes the internal framebuffer and Garnet `StreamingTexture` to match the
    # output viewport, preserving the previous frame smoothly without flashing black.
    def resize(new_width : Int32, new_height : Int32) : Bool
      nw = new_width.clamp(64, 1920)
      nh = new_height.clamp(64, 1080)
      return false if nw == @width && nh == @height

      old_w = @width
      old_h = @height
      old_front = @front

      new_front = Bytes.new(nw * nh * 4, 0_u8)
      nh.times do |y|
        sy = (y * old_h) // nh
        src_row = sy * old_w * 4
        dst_row = y * nw * 4
        nw.times do |x|
          sx = (x * old_w) // nw
          si = src_row + sx * 4
          di = dst_row + x * 4
          new_front[di] = old_front[si]
          new_front[di + 1] = old_front[si + 1]
          new_front[di + 2] = old_front[si + 2]
          new_front[di + 3] = 255_u8
        end
      end

      @width = nw
      @height = nh
      @front = new_front
      @back = Bytes.new(nw * nh * 4, 0_u8)
      @comp_out = Bytes.new(nw * nh * 4, 0_u8)
      @streaming_texture = Garnet::Graphics::StreamingTexture.new(
        @width,
        @height,
        format: Garnet::Graphics::ColorFormat::RGBA8,
      )
      @streaming_texture.update(@front)
      linear = Garnet::Graphics::Sampler.new(Garnet::Graphics::Filter::Linear)
      @material = Garnet::Graphics::Material.new(@streaming_texture.region, linear)
      true
    end

    def current_preset : Preset
      @presets[@preset_index]
    end

    # Loads a single `.milk` preset (from `Preset.from_io`, `Preset.from_file`, or `Preset.parse`)
    # and makes it active immediately.
    def load_preset(preset : Preset, *, replace : Bool = false) : Preset
      if replace
        @presets = [preset]
        @preset_index = 0
      else
        @presets << preset
        @preset_index = @presets.size - 1
      end
      @preset_time = 0.0
      compile_active_preset!
      preset
    end

    def load_io(io : IO, *, name : String = "Stream Preset", replace : Bool = false) : Preset
      load_preset(Preset.from_io(io, name: name), replace: replace)
    end

    def load_file(path : String, *, replace : Bool = false) : Preset
      load_preset(Preset.from_file(path), replace: replace)
    end

    def load_directory(dir : String, *, replace : Bool = true) : Int32
      loaded = Preset.load_directory(dir)
      return 0 if loaded.empty?
      if replace
        @presets = loaded
        @preset_index = 0
      else
        @presets.concat(loaded)
      end
      @preset_time = 0.0
      compile_active_preset!
      loaded.size
    end

    def select_preset(index : Int32) : Preset
      @preset_index = index % @presets.size
      @preset_time = 0.0
      compile_active_preset!
      current_preset
    end

    def next_preset : Preset
      select_preset(@preset_index + 1)
    end

    def prev_preset : Preset
      select_preset(@preset_index - 1)
    end

    def update(dt : Float64, analyzer : AudioAnalyzer) : Nil
      dt_c = dt.clamp(0.001, 0.1)
      @time += dt_c
      @preset_time += dt_c
      @frame_count += 1

      if @auto_cycle && @presets.size > 1 && @preset_time >= @cycle_interval
        next_preset
      end

      preset = current_preset

      # Compute MilkDrop-normalized bass / mid / treb (typically 0..2+, centered near 1.0)
      raw_bass = (analyzer.bass.to_f64 * 2.2).clamp(0.0, 4.0)
      raw_mid = (analyzer.mid.to_f64 * 2.2).clamp(0.0, 4.0)
      raw_treb = (analyzer.treble.to_f64 * 2.2).clamp(0.0, 4.0)

      alpha = 1.0 - Math.exp(-dt_c * 2.5)
      @bass_avg += (raw_bass - @bass_avg) * alpha
      @mid_avg += (raw_mid - @mid_avg) * alpha
      @treb_avg += (raw_treb - @treb_avg) * alpha

      # 1. Seed per-frame EEL2 variables
      fps = 1.0 / dt_c
      aspect_x = @width >= @height ? 1.0 : @height.to_f64 / @width.to_f64
      aspect_y = @width >= @height ? @height.to_f64 / @width.to_f64 : 1.0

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

      # 2. Run per_frame equations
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

      # 3. Compute 32x24 warp mesh (running per_pixel equations per vertex)
      compute_warp_mesh(
        preset, pf_zoom, pf_zoomexp, pf_rot, pf_cx, pf_cy, pf_dx, pf_dy, pf_sx, pf_sy, pf_warp,
        aspect_x, aspect_y,
      )

      ensure_cpu_shaders_compiled!

      # 4. Feedback warp pass from @front -> @back
      if @warp_shader.empty?
        render_warp_feedback(preset, pf_decay)
      else
        seed_shader_uniforms(@warp_shader, fps, raw_bass, raw_mid, raw_treb, aspect_x, aspect_y)
        render_warp_shader(preset)
      end

      # Swap buffers so @front holds the warped frame
      @front, @back = @back, @front

      # 5. Borders
      draw_border(@ctx.get(@s_ob_size), @ctx.get(@s_ob_r), @ctx.get(@s_ob_g), @ctx.get(@s_ob_b), @ctx.get(@s_ob_a), outer: true)
      draw_border(@ctx.get(@s_ib_size), @ctx.get(@s_ib_r), @ctx.get(@s_ib_g), @ctx.get(@s_ib_b), @ctx.get(@s_ib_a), outer: false)

      # 6. Custom Shapes (0..3)
      draw_custom_shapes(preset, aspect_y)

      # 7. Custom Waves (0..3)
      draw_custom_waves(preset, analyzer)

      # 8. Built-in Waveform
      draw_builtin_wave(preset, analyzer)

      # 9. Post-processing (solarize / invert)
      apply_post_fx(preset) if preset.invert || preset.solarize

      # 10. Composite shader pass (@front -> @comp_out, preserving @front for feedback)
      if @comp_shader.empty?
        @streaming_texture.update(@front)
      else
        seed_shader_uniforms(@comp_shader, fps, raw_bass, raw_mid, raw_treb, aspect_x, aspect_y)
        render_comp_shader(preset)
        @streaming_texture.update(@comp_out)
      end
    end

    private def ensure_cpu_shaders_compiled! : Nil
      return if @cpu_shaders_compiled
      @cpu_shaders_compiled = true
      preset = current_preset
      @warp_shader = Shader.compile(preset.warp_shader_code)
      @comp_shader = Shader.compile(preset.comp_shader_code)
    end

    private def compile_active_preset! : Nil
      preset = current_preset
      @ctx = EEL::Context.new
      bind_standard_slots!

      @pf_init = EEL.compile(preset.per_frame_init_code, @ctx)
      @pf_prog = EEL.compile(preset.per_frame_code, @ctx)
      @pp_prog = EEL.compile(preset.per_pixel_code, @ctx)
      @cpu_shaders_compiled = false
      @gpu_warp_shader = GpuShader.compile(preset.warp_shader_code, is_warp: true, name: "md_warp_#{preset.name.hash}")
      @gpu_comp_shader = GpuShader.compile(preset.comp_shader_code, is_warp: false, name: "md_comp_#{preset.name.hash}")
      @gpu_warp_failed = false
      @gpu_comp_failed = false
      @gpu_prewarmed_next_idx = -1
      @rand_preset = {
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
      }

      4.times do |i|
        w = preset.custom_waves[i]
        @wave_inits[i] = EEL.compile(w.init_code, @ctx)
        @wave_pfs[i] = EEL.compile(w.per_frame_code, @ctx)
        @wave_pps[i] = EEL.compile(w.per_point_code, @ctx)

        s = preset.custom_shapes[i]
        @shape_inits[i] = EEL.compile(s.init_code, @ctx)
        @shape_pfs[i] = EEL.compile(s.per_frame_code, @ctx)
      end

      # Execute per_frame_init once and snapshot q1..q32
      @ctx.reset_all
      @pf_init.run(@ctx)
      32.times { |i| @q_init[i] = @ctx.get(@q_slots[i]) }

      # Execute custom wave & shape init programs and snapshot t1..t8
      4.times do |i|
        8.times { |t| @ctx.set(@t_slots[t], 0.0) }
        @wave_inits[i].run(@ctx)
        8.times { |t| @wave_t_inits[i][t] = @ctx.get(@t_slots[t]) }

        8.times { |t| @ctx.set(@t_slots[t], 0.0) }
        @shape_inits[i].run(@ctx)
        8.times { |t| @shape_t_inits[i][t] = @ctx.get(@t_slots[t]) }
      end
    end

    private def bind_standard_slots! : Nil
      @s_time = @ctx.slot("time")
      @s_frame = @ctx.slot("frame")
      @s_fps = @ctx.slot("fps")
      @s_progress = @ctx.slot("progress")
      @s_bass = @ctx.slot("bass")
      @s_mid = @ctx.slot("mid")
      @s_treb = @ctx.slot("treb")
      @s_bass_att = @ctx.slot("bass_att")
      @s_mid_att = @ctx.slot("mid_att")
      @s_treb_att = @ctx.slot("treb_att")
      @s_meshx = @ctx.slot("meshx")
      @s_meshy = @ctx.slot("meshy")
      @s_aspectx = @ctx.slot("aspectx")
      @s_aspecty = @ctx.slot("aspecty")
      @s_zoom = @ctx.slot("zoom")
      @s_zoomexp = @ctx.slot("zoomexp")
      @s_rot = @ctx.slot("rot")
      @s_cx = @ctx.slot("cx")
      @s_cy = @ctx.slot("cy")
      @s_dx = @ctx.slot("dx")
      @s_dy = @ctx.slot("dy")
      @s_sx = @ctx.slot("sx")
      @s_sy = @ctx.slot("sy")
      @s_warp = @ctx.slot("warp")
      @s_decay = @ctx.slot("decay")
      @s_wave_r = @ctx.slot("wave_r")
      @s_wave_g = @ctx.slot("wave_g")
      @s_wave_b = @ctx.slot("wave_b")
      @s_wave_a = @ctx.slot("wave_a")
      @s_wave_x = @ctx.slot("wave_x")
      @s_wave_y = @ctx.slot("wave_y")
      @s_wave_mode = @ctx.slot("wave_mode")
      @s_ob_size = @ctx.slot("ob_size")
      @s_ob_r = @ctx.slot("ob_r")
      @s_ob_g = @ctx.slot("ob_g")
      @s_ob_b = @ctx.slot("ob_b")
      @s_ob_a = @ctx.slot("ob_a")
      @s_ib_size = @ctx.slot("ib_size")
      @s_ib_r = @ctx.slot("ib_r")
      @s_ib_g = @ctx.slot("ib_g")
      @s_ib_b = @ctx.slot("ib_b")
      @s_ib_a = @ctx.slot("ib_a")
      @s_x = @ctx.slot("x")
      @s_y = @ctx.slot("y")
      @s_rad = @ctx.slot("rad")
      @s_ang = @ctx.slot("ang")
      @s_r = @ctx.slot("r")
      @s_g = @ctx.slot("g")
      @s_b = @ctx.slot("b")
      @s_a = @ctx.slot("a")
      @s_r2 = @ctx.slot("r2")
      @s_g2 = @ctx.slot("g2")
      @s_b2 = @ctx.slot("b2")
      @s_a2 = @ctx.slot("a2")
      @s_border_r = @ctx.slot("border_r")
      @s_border_g = @ctx.slot("border_g")
      @s_border_b = @ctx.slot("border_b")
      @s_border_a = @ctx.slot("border_a")
      @s_sides = @ctx.slot("sides")
      @s_additive = @ctx.slot("additive")
      @s_thick = @ctx.slot("thick")
      @s_instance = @ctx.slot("instance")
      @s_num_inst = @ctx.slot("num_inst")
      @s_sample = @ctx.slot("sample")
      @s_value1 = @ctx.slot("value1")
      @s_value2 = @ctx.slot("value2")

      32.times { |i| @q_slots[i] = @ctx.slot("q#{i + 1}") }
      8.times { |i| @t_slots[i] = @ctx.slot("t#{i + 1}") }
    end

    private def compute_warp_mesh(
      preset : Preset,
      pf_zoom : Float64,
      pf_zoomexp : Float64,
      pf_rot : Float64,
      pf_cx : Float64,
      pf_cy : Float64,
      pf_dx : Float64,
      pf_dy : Float64,
      pf_sx : Float64,
      pf_sy : Float64,
      pf_warp : Float64,
      aspect_x : Float64,
      aspect_y : Float64,
    ) : Nil
      has_pp = !@pp_prog.empty?
      warp_t = @time * preset.warp_anim_speed
      warp_scale = preset.warp_scale
      f0 = 11.68 + 4.0 * Math.cos(warp_t * 1.413 + 10.0)
      f1 = 8.77 + 3.0 * Math.cos(warp_t * 1.113 + 7.0)
      f2 = 10.54 + 3.0 * Math.cos(warp_t * 1.233 + 3.0)
      f3 = 11.49 + 4.0 * Math.cos(warp_t * 0.933 + 5.0)
      cols = MESH_X + 1

      (MESH_Y + 1).times do |gy|
        yn = gy.to_f64 / MESH_Y.to_f64
        dy_c = (yn - 0.5) * 2.0
        (MESH_X + 1).times do |gx|
          xn = gx.to_f64 / MESH_X.to_f64
          dx_c = (xn - 0.5) * 2.0
          rad = Math.sqrt(dx_c * dx_c + dy_c * dy_c)
          ang = Math.atan2(dy_c, dx_c)

          z = pf_zoom
          ze = pf_zoomexp
          rot = pf_rot
          cx = pf_cx
          cy = pf_cy
          dx = pf_dx
          dy = pf_dy
          sx = pf_sx
          sy = pf_sy
          warp = pf_warp

          if has_pp
            @ctx.set(@s_x, xn)
            @ctx.set(@s_y, yn)
            @ctx.set(@s_rad, rad)
            @ctx.set(@s_ang, ang)
            @ctx.set(@s_zoom, pf_zoom)
            @ctx.set(@s_zoomexp, pf_zoomexp)
            @ctx.set(@s_rot, pf_rot)
            @ctx.set(@s_cx, pf_cx)
            @ctx.set(@s_cy, pf_cy)
            @ctx.set(@s_dx, pf_dx)
            @ctx.set(@s_dy, pf_dy)
            @ctx.set(@s_sx, pf_sx)
            @ctx.set(@s_sy, pf_sy)
            @ctx.set(@s_warp, pf_warp)

            @pp_prog.run(@ctx)

            z = @ctx.get(@s_zoom)
            ze = @ctx.get(@s_zoomexp)
            rot = @ctx.get(@s_rot)
            cx = @ctx.get(@s_cx)
            cy = @ctx.get(@s_cy)
            dx = @ctx.get(@s_dx)
            dy = @ctx.get(@s_dy)
            sx = @ctx.get(@s_sx)
            sy = @ctx.get(@s_sy)
            warp = @ctx.get(@s_warp)
          end

          # MilkDrop zoomexp & affine warp around (cx, cy)
          z = z.clamp(0.1, 10.0)
          ze = ze.clamp(0.01, 10.0)
          sx = sx.abs < 0.01 ? 1.0 : sx
          sy = sy.abs < 0.01 ? 1.0 : sy

          zoom_factor = z ** (ze ** (rad * 2.0 - 1.0))
          zoom_factor = 1.0 if !zoom_factor.finite? || zoom_factor.abs < 0.01
          inv_z = 1.0 / zoom_factor

          u = (xn - cx) * inv_z / sx
          v = (yn - cy) * inv_z / sy

          # Rotation (aspect-corrected)
          if rot.abs > 1e-6
            cos_r = Math.cos(rot)
            sin_r = Math.sin(rot)
            u_a = u
            v_a = v * aspect_y
            ru = u_a * cos_r - v_a * sin_r
            rv = (u_a * sin_r + v_a * cos_r) / aspect_y
            u = ru
            v = rv
          end

          u += cx - dx
          v += cy - dy

          # MilkDrop organic sinusoidal warp field
          if warp.abs > 1e-5
            wu = 0.0035 * warp * (
              Math.sin(warp_t * 0.333 + warp_scale * (u * f0 - v * f3)) +
              Math.cos(warp_t * 0.753 - warp_scale * (u * f1 - v * f2))
            )
            wv = 0.0035 * warp * (
              Math.cos(warp_t * 0.375 - warp_scale * (u * f2 + v * f1)) +
              Math.sin(warp_t * 0.825 + warp_scale * (u * f0 + v * f3))
            )
            u += wu
            v += wv
          end

          idx = gy * cols + gx
          @mesh_u[idx] = (u.finite? ? u : xn).to_f32
          @mesh_v[idx] = (v.finite? ? v : yn).to_f32
        end
      end
    end

    private def render_warp_feedback(preset : Preset, decay : Float32) : Nil
      w = @width
      h = @height
      wf = (w - 1).to_f32
      hf = (h - 1).to_f32
      src = @front.to_unsafe
      dst = @back.to_unsafe
      cols = MESH_X + 1
      wrap = preset.tex_wrap
      echo_a = preset.video_echo_alpha.to_f32
      echo_z = preset.video_echo_zoom.clamp(0.2, 4.0).to_f32
      echo_orient = preset.video_echo_orientation
      has_echo = echo_a > 0.01_f32
      inv_echo_z = 1.0_f32 / echo_z
      darken_center = preset.darken_center

      MESH_Y.times do |gy|
        y0 = (gy * h) // MESH_Y
        y1 = ((gy + 1) * h) // MESH_Y
        row_h = {y1 - y0, 1}.max
        inv_rh = 1.0_f32 / row_h.to_f32
        row0 = gy * cols
        row1 = (gy + 1) * cols

        MESH_X.times do |gx|
          x0 = (gx * w) // MESH_X
          x1 = ((gx + 1) * w) // MESH_X
          col_w = {x1 - x0, 1}.max
          inv_cw = 1.0_f32 / col_w.to_f32

          u00 = @mesh_u[row0 + gx]; v00 = @mesh_v[row0 + gx]
          u10 = @mesh_u[row0 + gx + 1]; v10 = @mesh_v[row0 + gx + 1]
          u01 = @mesh_u[row1 + gx]; v01 = @mesh_v[row1 + gx]
          u11 = @mesh_u[row1 + gx + 1]; v11 = @mesh_v[row1 + gx + 1]

          py = y0
          while py < y1
            ty = (py - y0).to_f32 * inv_rh
            ul = u00 + (u01 - u00) * ty
            vl = v00 + (v01 - v00) * ty
            ur = u10 + (u11 - u10) * ty
            vr = v10 + (v11 - v10) * ty
            du = (ur - ul) * inv_cw
            dv = (vr - vl) * inv_cw
            u = ul
            v = vl

            row_off = py * w
            px = x0
            while px < x1
              su = u
              sv = v
              if wrap
                su = su - su.floor
                sv = sv - sv.floor
              else
                su = su.clamp(0.0_f32, 1.0_f32)
                sv = sv.clamp(0.0_f32, 1.0_f32)
              end

              fx = su * wf
              fy = sv * hf
              ix = fx.to_i
              iy = fy.to_i
              ix = w - 2 if ix > w - 2
              iy = h - 2 if iy > h - 2
              ix = 0 if ix < 0
              iy = 0 if iy < 0
              tx = fx - ix
              ty_b = fy - iy

              i00 = (iy * w + ix) * 4
              i10 = i00 + 4
              i01 = i00 + w * 4
              i11 = i01 + 4

              w00 = (1.0_f32 - tx) * (1.0_f32 - ty_b)
              w10 = tx * (1.0_f32 - ty_b)
              w01 = (1.0_f32 - tx) * ty_b
              w11 = tx * ty_b

              r = (src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11) * decay
              g = (src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11) * decay
              b = (src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11) * decay

              if has_echo
                eu = (px.to_f32 / wf - 0.5_f32) * inv_echo_z + 0.5_f32
                ev = (py.to_f32 / hf - 0.5_f32) * inv_echo_z + 0.5_f32
                eu = 1.0_f32 - eu if (echo_orient & 1) != 0
                ev = 1.0_f32 - ev if (echo_orient & 2) != 0
                ex = (eu.clamp(0.0_f32, 1.0_f32) * wf).to_i.clamp(0, w - 1)
                ey = (ev.clamp(0.0_f32, 1.0_f32) * hf).to_i.clamp(0, h - 1)
                ei = (ey * w + ex) * 4
                inv_ea = 1.0_f32 - echo_a
                r = r * inv_ea + src[ei] * echo_a
                g = g * inv_ea + src[ei + 1] * echo_a
                b = b * inv_ea + src[ei + 2] * echo_a
              end

              if darken_center
                dcx = px.to_f32 / wf - 0.5_f32
                dcy = py.to_f32 / hf - 0.5_f32
                if dcx * dcx + dcy * dcy < 0.0025_f32
                  r *= 0.92_f32
                  g *= 0.92_f32
                  b *= 0.92_f32
                end
              end

              di = (row_off + px) * 4
              dst[di] = r.clamp(0.0_f32, 255.0_f32).to_u8
              dst[di + 1] = g.clamp(0.0_f32, 255.0_f32).to_u8
              dst[di + 2] = b.clamp(0.0_f32, 255.0_f32).to_u8
              dst[di + 3] = 255_u8

              u += du
              v += dv
              px += 1
            end
            py += 1
          end
        end
      end
    end

    private def seed_shader_uniforms(
      prog : Shader::Program,
      fps : Float64,
      raw_bass : Float64,
      raw_mid : Float64,
      raw_treb : Float64,
      aspect_x : Float64,
      aspect_y : Float64,
    ) : Nil
      ctx = prog.ctx
      t = @time.to_f32
      ctx.set(prog.s_time, Shader::Vec4.scalar(t))
      ctx.set(prog.s_frame, Shader::Vec4.scalar(@frame_count.to_f32))
      ctx.set(prog.s_fps, Shader::Vec4.scalar(fps.to_f32))
      ctx.set(prog.s_progress, Shader::Vec4.scalar((@preset_time / @cycle_interval).clamp(0.0, 1.0).to_f32))
      ctx.set(prog.s_bass, Shader::Vec4.scalar(raw_bass.to_f32))
      ctx.set(prog.s_mid, Shader::Vec4.scalar(raw_mid.to_f32))
      ctx.set(prog.s_treb, Shader::Vec4.scalar(raw_treb.to_f32))
      ctx.set(prog.s_bass_att, Shader::Vec4.scalar(@bass_avg.to_f32))
      ctx.set(prog.s_mid_att, Shader::Vec4.scalar(@mid_avg.to_f32))
      ctx.set(prog.s_treb_att, Shader::Vec4.scalar(@treb_avg.to_f32))
      ax = aspect_x.to_f32
      ay = aspect_y.to_f32
      ctx.set(prog.s_aspect, Shader::Vec4.v4(ax, ay, 1.0_f32 / ax, 1.0_f32 / ay))
      wf = @width.to_f32
      hf = @height.to_f32
      ctx.set(prog.s_texsize, Shader::Vec4.v4(wf, hf, 1.0_f32 / wf, 1.0_f32 / hf))
      ctx.set(prog.s_roam_cos, Shader::Vec4.v4(
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.31_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.43_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.57_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.71_f32),
      ))
      ctx.set(prog.s_roam_sin, Shader::Vec4.v4(
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.31_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.43_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.57_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.71_f32),
      ))
      ctx.set(prog.s_slow_roam_cos, Shader::Vec4.v4(
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.07_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.11_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.13_f32),
        0.5_f32 + 0.5_f32 * Math.cos(t * 0.17_f32),
      ))
      ctx.set(prog.s_slow_roam_sin, Shader::Vec4.v4(
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.07_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.11_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.13_f32),
        0.5_f32 + 0.5_f32 * Math.sin(t * 0.17_f32),
      ))
      ctx.set(prog.s_hue_shader, Shader::Vec4.v4(1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32))
      @rand_frame = {
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
        @shader_rng.rand.to_f32,
      }
      ctx.set(prog.s_rand_frame, Shader::Vec4.v4(@rand_frame[0], @rand_frame[1], @rand_frame[2], @rand_frame[3]))
      ctx.set(prog.s_rand_preset, Shader::Vec4.v4(@rand_preset[0], @rand_preset[1], @rand_preset[2], @rand_preset[3]))
      32.times { |i| ctx.set(prog.q_slots[i], Shader::Vec4.scalar(@ctx.get(@q_slots[i]).to_f32)) }
    end

    private def render_warp_shader(preset : Preset) : Nil
      w = @width
      h = @height
      inv_w = 1.0_f32 / {w - 1, 1}.max.to_f32
      inv_h = 1.0_f32 / {h - 1, 1}.max.to_f32
      cols = MESH_X + 1
      dst = @back.to_unsafe

      env = Shader::SampleEnv.new(@front, w, h, preset.tex_wrap)
      env.prepare_blurs!(@warp_shader.uses_blur1?, @warp_shader.uses_blur2?, @warp_shader.uses_blur3?)

      MESH_Y.times do |gy|
        y0 = (gy * h) // MESH_Y
        y1 = ((gy + 1) * h) // MESH_Y
        row_h = {y1 - y0, 1}.max
        inv_rh = 1.0_f32 / row_h.to_f32
        row0 = gy * cols
        row1 = (gy + 1) * cols

        MESH_X.times do |gx|
          x0 = (gx * w) // MESH_X
          x1 = ((gx + 1) * w) // MESH_X
          col_w = {x1 - x0, 1}.max
          inv_cw = 1.0_f32 / col_w.to_f32

          u00 = @mesh_u[row0 + gx]; v00 = @mesh_v[row0 + gx]
          u10 = @mesh_u[row0 + gx + 1]; v10 = @mesh_v[row0 + gx + 1]
          u01 = @mesh_u[row1 + gx]; v01 = @mesh_v[row1 + gx]
          u11 = @mesh_u[row1 + gx + 1]; v11 = @mesh_v[row1 + gx + 1]

          py = y0
          while py < y1
            ty = (py - y0).to_f32 * inv_rh
            ul = u00 + (u01 - u00) * ty
            vl = v00 + (v01 - v00) * ty
            ur = u10 + (u11 - u10) * ty
            vr = v10 + (v11 - v10) * ty
            du = (ur - ul) * inv_cw
            dv = (vr - vl) * inv_cw
            u = ul
            v = vl

            v_orig = py.to_f32 * inv_h
            dy_c = (v_orig - 0.5_f32) * 2.0_f32
            row_off = py * w
            px = x0
            while px < x1
              u_orig = px.to_f32 * inv_w
              dx_c = (u_orig - 0.5_f32) * 2.0_f32
              rad = Math.sqrt(dx_c * dx_c + dy_c * dy_c)
              ang = Math.atan2(dy_c, dx_c)

              ret = @warp_shader.eval_pixel(env, u, v, u_orig, v_orig, rad, ang)
              di = (row_off + px) * 4
              dst[di] = ((ret.x.finite? ? ret.x : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
              dst[di + 1] = ((ret.y.finite? ? ret.y : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
              dst[di + 2] = ((ret.z.finite? ? ret.z : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
              dst[di + 3] = 255_u8

              u += du
              v += dv
              px += 1
            end
            py += 1
          end
        end
      end
    end

    private def render_comp_shader(preset : Preset) : Nil
      w = @width
      h = @height
      inv_w = 1.0_f32 / {w - 1, 1}.max.to_f32
      inv_h = 1.0_f32 / {h - 1, 1}.max.to_f32
      dst = @comp_out.to_unsafe

      env = Shader::SampleEnv.new(@front, w, h, preset.tex_wrap)
      env.prepare_blurs!(@comp_shader.uses_blur1?, @comp_shader.uses_blur2?, @comp_shader.uses_blur3?)

      h.times do |py|
        v = py.to_f32 * inv_h
        dy_c = (v - 0.5_f32) * 2.0_f32
        row_off = py * w
        w.times do |px|
          u = px.to_f32 * inv_w
          dx_c = (u - 0.5_f32) * 2.0_f32
          rad = Math.sqrt(dx_c * dx_c + dy_c * dy_c)
          ang = Math.atan2(dy_c, dx_c)

          ret = @comp_shader.eval_pixel(env, u, v, u, v, rad, ang)
          di = (row_off + px) * 4
          dst[di] = ((ret.x.finite? ? ret.x : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
          dst[di + 1] = ((ret.y.finite? ? ret.y : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
          dst[di + 2] = ((ret.z.finite? ? ret.z : 0.0_f32).clamp(0.0_f32, 1.0_f32) * 255.0_f32).to_u8
          dst[di + 3] = 255_u8
        end
      end
    end

    private def draw_border(size : Float64, r : Float64, g : Float64, b : Float64, a : Float64, *, outer : Bool) : Nil
      return if size <= 0.0005 || a <= 0.005
      px_thick = (size.clamp(0.0, 0.25) * {@width, @height}.min * 0.5).round.to_i
      return if px_thick <= 0
      inset = outer ? 0 : (@ctx.get(@s_ob_size).clamp(0.0, 0.25) * {@width, @height}.min * 0.5).round.to_i
      cr = (r.clamp(0.0, 1.0) * 255.0).to_f32
      cg = (g.clamp(0.0, 1.0) * 255.0).to_f32
      cb = (b.clamp(0.0, 1.0) * 255.0).to_f32
      ca = a.clamp(0.0, 1.0).to_f32

      x_start = inset
      x_end = @width - inset - 1
      y_start = inset
      y_end = @height - inset - 1
      return if x_start >= x_end || y_start >= y_end

      px_thick.times do |t|
        yt = y_start + t
        yb = y_end - t
        if yt <= yb
          x_start.upto(x_end) do |x|
            blend_pixel(x, yt, cr, cg, cb, ca, additive: false)
            blend_pixel(x, yb, cr, cg, cb, ca, additive: false) if yb != yt
          end
        end
        xl = x_start + t
        xr = x_end - t
        if xl <= xr
          (y_start + px_thick).upto(y_end - px_thick) do |y|
            blend_pixel(xl, y, cr, cg, cb, ca, additive: false)
            blend_pixel(xr, y, cr, cg, cb, ca, additive: false) if xr != xl
          end
        end
      end
    end

    private def draw_custom_shapes(preset : Preset, aspect_y : Float64) : Nil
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
          add = @ctx.get(@s_additive) >= 0.5
          thick = @ctx.get(@s_thick) >= 0.5
          cx = @ctx.get(@s_x) * @width
          cy = (1.0 - @ctx.get(@s_y)) * @height
          rad_y = @ctx.get(@s_rad).clamp(0.0, 2.0) * @height * 0.5
          rad_x = rad_y # circular in pixel space
          ang0 = @ctx.get(@s_ang)

          r1 = (@ctx.get(@s_r).clamp(0.0, 1.0) * 255.0).to_f32
          g1 = (@ctx.get(@s_g).clamp(0.0, 1.0) * 255.0).to_f32
          b1 = (@ctx.get(@s_b).clamp(0.0, 1.0) * 255.0).to_f32
          a1 = @ctx.get(@s_a).clamp(0.0, 1.0).to_f32

          r2 = (@ctx.get(@s_r2).clamp(0.0, 1.0) * 255.0).to_f32
          g2 = (@ctx.get(@s_g2).clamp(0.0, 1.0) * 255.0).to_f32
          b2 = (@ctx.get(@s_b2).clamp(0.0, 1.0) * 255.0).to_f32
          a2 = @ctx.get(@s_a2).clamp(0.0, 1.0).to_f32

          if rad_y > 1.0 && (a1 > 0.005_f32 || a2 > 0.005_f32)
            fill_radial_polygon(cx.to_f32, cy.to_f32, rad_x.to_f32, rad_y.to_f32, sides, ang0.to_f32,
              r1, g1, b1, a1, r2, g2, b2, a2, additive: add)
          end

          ba = @ctx.get(@s_border_a).clamp(0.0, 1.0).to_f32
          if rad_y > 1.0 && ba > 0.005_f32
            br = (@ctx.get(@s_border_r).clamp(0.0, 1.0) * 255.0).to_f32
            bg = (@ctx.get(@s_border_g).clamp(0.0, 1.0) * 255.0).to_f32
            bb = (@ctx.get(@s_border_b).clamp(0.0, 1.0) * 255.0).to_f32
            step = (Math::PI * 2.0) / sides.to_f64
            prev_x = cx + Math.cos(ang0) * rad_x
            prev_y = cy + Math.sin(ang0) * rad_y
            1.upto(sides) do |k|
              theta = ang0 + k * step
              nx = cx + Math.cos(theta) * rad_x
              ny = cy + Math.sin(theta) * rad_y
              draw_line(prev_x.to_f32, prev_y.to_f32, nx.to_f32, ny.to_f32, br, bg, bb, ba, thick: thick, additive: add)
              prev_x = nx
              prev_y = ny
            end
          end
        end
      end
    end

    private def draw_custom_waves(preset : Preset, analyzer : AudioAnalyzer) : Nil
      4.times do |idx|
        w = preset.custom_waves[idx]
        next unless w.enabled
        pf = @wave_pfs[idx]
        pp = @wave_pps[idx]

        8.times { |t| @ctx.set(@t_slots[t], @wave_t_inits[idx][t]) }
        @ctx.set(@s_r, w.r); @ctx.set(@s_g, w.g); @ctx.set(@s_b, w.b); @ctx.set(@s_a, w.a)
        pf.run(@ctx) unless pf.empty?

        base_r = @ctx.get(@s_r); base_g = @ctx.get(@s_g); base_b = @ctx.get(@s_b); base_a = @ctx.get(@s_a)
        samples = w.samples.clamp(8, 256)
        inv_s = 1.0 / {samples - 1, 1}.max.to_f64

        prev_x = 0.0_f32
        prev_y = 0.0_f32
        has_prev = false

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

          px = (@ctx.get(@s_x) * @width).to_f32
          py = ((1.0 - @ctx.get(@s_y)) * @height).to_f32
          cr = (@ctx.get(@s_r).clamp(0.0, 1.0) * 255.0).to_f32
          cg = (@ctx.get(@s_g).clamp(0.0, 1.0) * 255.0).to_f32
          cb = (@ctx.get(@s_b).clamp(0.0, 1.0) * 255.0).to_f32
          ca = @ctx.get(@s_a).clamp(0.0, 1.0).to_f32

          if w.use_dots
            draw_dot(px.to_i, py.to_i, cr, cg, cb, ca, thick: w.draw_thick, additive: w.additive)
          elsif has_prev
            draw_line(prev_x, prev_y, px, py, cr, cg, cb, ca, thick: w.draw_thick, additive: w.additive)
          end
          prev_x = px
          prev_y = py
          has_prev = true
        end
      end
    end

    private def draw_builtin_wave(preset : Preset, analyzer : AudioAnalyzer) : Nil
      wa = @ctx.get(@s_wave_a).clamp(0.0, 1.0)
      if preset.mod_wave_alpha_by_volume
        vol = (analyzer.energy.to_f64 * 2.0)
        span = preset.mod_wave_alpha_end - preset.mod_wave_alpha_start
        if span.abs > 1e-4
          wa *= ((vol - preset.mod_wave_alpha_start) / span).clamp(0.0, 1.0)
        end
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
      cr = (wr * 255.0).to_f32
      cg = (wg * 255.0).to_f32
      cb = (wb * 255.0).to_f32
      ca = wa.to_f32

      wx_c = @ctx.get(@s_wave_x) * @width
      wy_c = (1.0 - @ctx.get(@s_wave_y)) * @height
      scale = preset.wave_scale
      mode = @ctx.get(@s_wave_mode).round.to_i % 8
      min_dim = {@width, @height}.min.to_f64
      steps = 192
      add = preset.additive_waves
      thick = preset.wave_thick
      dots = preset.wave_dots

      prev_x = 0.0_f32
      prev_y = 0.0_f32
      has_prev = false

      steps.times do |i|
        frac = i.to_f64 / (steps - 1).to_f64
        widx = (i * (AudioAnalyzer::FFT_SIZE // steps)) & (AudioAnalyzer::FFT_SIZE - 1)
        s1 = analyzer.wave_l[widx].to_f64 * scale
        s2 = analyzer.wave_r[widx].to_f64 * scale

        px, py = case mode
                 when 0 # Circular oscilloscope
                   ang = frac * Math::PI * 2.0
                   rad = min_dim * (0.24 + 0.16 * s1)
                   {wx_c + Math.cos(ang) * rad, wy_c + Math.sin(ang) * rad}
                 when 1 # X-Y Lissajous
                   {wx_c + s1 * min_dim * 0.38, wy_c + s2 * min_dim * 0.38}
                 when 2, 3 # Centered radial starburst
                   ang = frac * Math::PI * 2.0 + @time * 0.6
                   rad = min_dim * (0.04 + 0.34 * s1.abs)
                   {wx_c + Math.cos(ang) * rad, wy_c + Math.sin(ang) * rad}
                 when 5 # Centered spirograph
                   ang = frac * Math::PI * 4.0 + @time * 0.5
                   rad = min_dim * (0.18 + 0.14 * Math.sin(ang * 2.0) + 0.14 * s1)
                   {wx_c + Math.cos(ang) * rad, wy_c + Math.sin(ang) * rad}
                 when 4, 7 # Dual horizontal lines
                   {frac * @width, wy_c + s1 * @height * 0.22 - @height * 0.08}
                 else # Mode 6: Classic horizontal oscilloscope
                   {frac * @width, wy_c + s1 * @height * 0.25}
                 end

        if dots
          draw_dot(px.to_i, py.to_i, cr, cg, cb, ca, thick: thick, additive: add)
        elsif has_prev
          draw_line(prev_x, prev_y, px.to_f32, py.to_f32, cr, cg, cb, ca, thick: thick, additive: add)
        end
        prev_x = px.to_f32
        prev_y = py.to_f32
        has_prev = true
      end
    end

    private def apply_post_fx(preset : Preset) : Nil
      ptr = @front.to_unsafe
      n = @width * @height * 4
      i = 0
      while i < n
        if preset.solarize
          ptr[i] = (ptr[i] > 127_u8 ? (255_u8 - ptr[i]) : ptr[i]) &* 2_u8
          ptr[i + 1] = (ptr[i + 1] > 127_u8 ? (255_u8 - ptr[i + 1]) : ptr[i + 1]) &* 2_u8
          ptr[i + 2] = (ptr[i + 2] > 127_u8 ? (255_u8 - ptr[i + 2]) : ptr[i + 2]) &* 2_u8
        end
        if preset.invert
          ptr[i] = 255_u8 - ptr[i]
          ptr[i + 1] = 255_u8 - ptr[i + 1]
          ptr[i + 2] = 255_u8 - ptr[i + 2]
        end
        i += 4
      end
    end

    private def fill_radial_polygon(
      cx : Float32, cy : Float32, rx : Float32, ry : Float32, sides : Int32, ang0 : Float32,
      r1 : Float32, g1 : Float32, b1 : Float32, a1 : Float32,
      r2 : Float32, g2 : Float32, b2 : Float32, a2 : Float32,
      *, additive : Bool,
    ) : Nil
      min_x = (cx - rx).floor.to_i.clamp(0, @width - 1)
      max_x = (cx + rx).ceil.to_i.clamp(0, @width - 1)
      min_y = (cy - ry).floor.to_i.clamp(0, @height - 1)
      max_y = (cy + ry).ceil.to_i.clamp(0, @height - 1)
      return if min_x > max_x || min_y > max_y || rx <= 0.5_f32 || ry <= 0.5_f32

      inv_rx = 1.0_f32 / rx
      inv_ry = 1.0_f32 / ry
      sector = (Math::PI * 2.0 / sides.to_f64).to_f32
      half_sector = sector * 0.5_f32
      cos_half = Math.cos(half_sector).to_f32

      min_y.upto(max_y) do |py|
        dy = (py.to_f32 - cy) * inv_ry
        min_x.upto(max_x) do |px|
          dx = (px.to_f32 - cx) * inv_rx
          dist = Math.sqrt(dx * dx + dy * dy)
          next if dist > 1.0_f32

          if sides < 20
            theta = Math.atan2(dy, dx) - ang0
            rel = ((theta % sector) + sector) % sector - half_sector
            edge_r = cos_half / {Math.cos(rel), 0.01_f32}.max
            next if dist > edge_r
            t = (dist / edge_r).clamp(0.0_f32, 1.0_f32)
          else
            t = dist
          end

          cr = r1 + (r2 - r1) * t
          cg = g1 + (g2 - g1) * t
          cb = b1 + (b2 - b1) * t
          ca = a1 + (a2 - a1) * t
          blend_pixel(px, py, cr, cg, cb, ca, additive: additive) if ca > 0.005_f32
        end
      end
    end

    private def draw_dot(x : Int32, y : Int32, r : Float32, g : Float32, b : Float32, a : Float32, *, thick : Bool, additive : Bool) : Nil
      blend_pixel(x, y, r, g, b, a, additive: additive)
      if thick
        blend_pixel(x + 1, y, r, g, b, a * 0.6_f32, additive: additive)
        blend_pixel(x - 1, y, r, g, b, a * 0.6_f32, additive: additive)
        blend_pixel(x, y + 1, r, g, b, a * 0.6_f32, additive: additive)
        blend_pixel(x, y - 1, r, g, b, a * 0.6_f32, additive: additive)
      end
    end

    private def draw_line(
      x0 : Float32, y0 : Float32, x1 : Float32, y1 : Float32,
      r : Float32, g : Float32, b : Float32, a : Float32,
      *, thick : Bool, additive : Bool,
    ) : Nil
      return unless x0.finite? && y0.finite? && x1.finite? && y1.finite?
      dx = x1 - x0
      dy = y1 - y0
      steps = {dx.abs, dy.abs}.max.ceil.to_i
      return if steps <= 0 || steps > 2048
      sx = dx / steps.to_f32
      sy = dy / steps.to_f32
      cx = x0
      cy = y0
      (steps + 1).times do
        draw_dot(cx.round.to_i, cy.round.to_i, r, g, b, a, thick: thick, additive: additive)
        cx += sx
        cy += sy
      end
    end

    @[AlwaysInline]
    private def blend_pixel(x : Int32, y : Int32, r : Float32, g : Float32, b : Float32, a : Float32, *, additive : Bool) : Nil
      return if x < 0 || x >= @width || y < 0 || y >= @height
      idx = (y * @width + x) * 4
      ptr = @front.to_unsafe
      if additive
        nr = ptr[idx].to_f32 + r * a
        ng = ptr[idx + 1].to_f32 + g * a
        nb = ptr[idx + 2].to_f32 + b * a
      else
        inv = 1.0_f32 - a
        nr = ptr[idx].to_f32 * inv + r * a
        ng = ptr[idx + 1].to_f32 * inv + g * a
        nb = ptr[idx + 2].to_f32 * inv + b * a
      end
      ptr[idx] = nr.clamp(0.0_f32, 255.0_f32).to_u8
      ptr[idx + 1] = ng.clamp(0.0_f32, 255.0_f32).to_u8
      ptr[idx + 2] = nb.clamp(0.0_f32, 255.0_f32).to_u8
      ptr[idx + 3] = 255_u8
    end
  end
end
