require "spec"
require "../src/kino-milkdrop"

private def make_test_wav_io(duration_sec : Float64 = 0.5, freq : Float64 = 120.0, sample_rate : Int32 = 48_000) : IO::Memory
  num_frames = (duration_sec * sample_rate).to_i
  data_bytes = num_frames * 2 * 2
  io = IO::Memory.new
  io << "RIFF"
  io.write_bytes((36 + data_bytes).to_u32, IO::ByteFormat::LittleEndian)
  io << "WAVE"
  io << "fmt "
  io.write_bytes(16_u32, IO::ByteFormat::LittleEndian)
  io.write_bytes(1_u16, IO::ByteFormat::LittleEndian)
  io.write_bytes(2_u16, IO::ByteFormat::LittleEndian)
  io.write_bytes(sample_rate.to_u32, IO::ByteFormat::LittleEndian)
  io.write_bytes((sample_rate * 4).to_u32, IO::ByteFormat::LittleEndian)
  io.write_bytes(4_u16, IO::ByteFormat::LittleEndian)
  io.write_bytes(16_u16, IO::ByteFormat::LittleEndian)
  io << "data"
  io.write_bytes(data_bytes.to_u32, IO::ByteFormat::LittleEndian)
  num_frames.times do |i|
    s = (Math.sin(2.0 * Math::PI * freq * i / sample_rate) * 24_000.0).to_i16
    io.write_bytes(s, IO::ByteFormat::LittleEndian)
    io.write_bytes(s, IO::ByteFormat::LittleEndian)
  end
  io.rewind
  io
end

describe Milkdrop do
  describe Milkdrop::EEL do
    it "compiles and executes EEL2 arithmetic, trig, conditionals, and assignments" do
      ctx = Milkdrop::EEL::Context.new
      ctx["bass"] = 1.5
      ctx["time"] = 0.0

      prog = Milkdrop::EEL.compile(<<-EEL, ctx)
        // Per-frame test
        q1 = 1.0 + 0.25 * bass;
        q2 = if(above(bass, 1.0), sin(pi / 2), 0);
        q3 = min(max(-5, 2), 10) + pow(2, 3);
        q1 += 0.5;
      EEL

      prog.run(ctx)
      ctx["q1"].should be_close(1.875, 1e-6)
      ctx["q2"].should be_close(1.0, 1e-6)
      ctx["q3"].should be_close(10.0, 1e-6)
    end
  end

  describe Milkdrop::Preset do
    it "parses a .milk preset directly from any IO including per_frame, per_pixel, custom waves, and shapes" do
      milk = <<-MILK
        [preset00]
        fDecay=0.94
        zoom=1.03
        rot=0.02
        nWaveMode=6
        per_frame_init_1=q1 = 0.42;
        per_frame_1=zoom = 1.02 + 0.05 * bass;
        per_frame_2=wave_r = 0.5 + 0.5 * sin(time);
        per_pixel_1=rot = rot + 0.04 * rad;
        wavecode_0_enabled=1
        wavecode_0_samples=128
        wavecode_0_bAdditive=1
        wave_0_per_point1=x = sample; y = 0.5 + value1 * 0.3;
        shapecode_0_enabled=1
        shapecode_0_sides=6
        shape_0_per_frame1=rad = 0.1 + 0.1 * bass;
      MILK

      preset = Milkdrop::Preset.from_io(IO::Memory.new(milk), name: "IO Test")
      preset.name.should eq("IO Test")
      preset.decay.should be_close(0.94, 1e-6)
      preset.zoom.should be_close(1.03, 1e-6)
      preset.wave_mode.should eq(6)
      preset.per_frame_init_code.should contain("q1 = 0.42")
      preset.per_frame_code.should contain("wave_r")
      preset.per_pixel_code.should contain("0.04 * rad")
      preset.custom_waves[0].enabled.should be_true
      preset.custom_waves[0].samples.should eq(128)
      preset.custom_waves[0].per_point_code.should contain("value1")
      preset.custom_shapes[0].enabled.should be_true
      preset.custom_shapes[0].sides.should eq(6)
    end

    it "parses warp_ and comp_ HLSL shader blocks" do
      milk = <<-MILK
        [preset00]
        fDecay=0.95
        warp_1=`shader_body
        warp_2=`{
        warp_3=`    ret = tex2D(sampler_main, uv).xyz * 0.96;
        warp_4=`}
        comp_1=`shader_body
        comp_2=`{
        comp_3=`    ret = GetPixel(uv) + GetBlur1(uv) * 0.4;
        comp_4=`}
      MILK

      preset = Milkdrop::Preset.parse(milk, name: "Shader Preset")
      preset.warp_shader_code.should contain("tex2D(sampler_main, uv)")
      preset.comp_shader_code.should contain("GetBlur1(uv)")
    end
  end

  describe Milkdrop::Shader do
    it "executes warp_ and comp_ HLSL shaders and measurably alters rendered frames" do
      base_milk = <<-MILK
        [preset00]
        fDecay=0.95
        fWaveAlpha=0.9
        nWaveMode=6
        wave_r=0.2
        wave_g=0.8
        wave_b=0.2
      MILK

      warp_milk = base_milk + <<-MILK
        warp_1=`shader_body
        warp_2=`{
        warp_3=`    float3 c = tex2D(sampler_main, uv).xyz;
        warp_4=`    ret = c * 0.95 + float3(0.4, 0.0, 0.0) * saturate(1.0 - rad * 0.5);
        warp_5=`}
      MILK

      comp_milk = base_milk + <<-MILK
        comp_1=`shader_body
        comp_2=`{
        comp_3=`    float3 base = GetPixel(uv);
        comp_4=`    float3 blur = GetBlur1(uv);
        comp_5=`    ret = saturate(1.0 - base + blur * 0.25);
        comp_6=`}
      MILK

      analyzer = Milkdrop::AudioAnalyzer.new
      pcm = Slice(Float32).new(1024 * 2)
      1024.times do |i|
        v = Math.sin(2.0 * Math::PI * 220.0 * i / 48_000.0).to_f32
        pcm[i * 2] = v
        pcm[i * 2 + 1] = v
      end
      analyzer.push_stereo(pcm, 1024)
      analyzer.analyze(1.0 / 60.0)

      viz_base = Milkdrop::Visualizer.new(64, 48, preset: Milkdrop::Preset.parse(base_milk, name: "Base"), auto_cycle: false)
      viz_warp = Milkdrop::Visualizer.new(64, 48, preset: Milkdrop::Preset.parse(warp_milk, name: "Warp"), auto_cycle: false)
      viz_comp = Milkdrop::Visualizer.new(64, 48, preset: Milkdrop::Preset.parse(comp_milk, name: "Comp"), auto_cycle: false)

      3.times do
        viz_base.update(1.0 / 60.0, analyzer)
        viz_warp.update(1.0 / 60.0, analyzer)
        viz_comp.update(1.0 / 60.0, analyzer)
      end

      base_px = viz_base.pixels
      warp_px = viz_warp.pixels
      comp_px = viz_comp.pixels

      # Warp shader injects strong red channel relative to base
      base_r = (0...(base_px.size // 4)).sum { |i| base_px[i * 4].to_f64 } / (base_px.size // 4)
      warp_r = (0...(warp_px.size // 4)).sum { |i| warp_px[i * 4].to_f64 } / (warp_px.size // 4)
      warp_r.should be > base_r + 80.0

      # Comp shader inverts the dark background (0 -> ~255) and blends GetBlur1
      base_luma = (0...(base_px.size // 4)).sum { |i| base_px[i * 4].to_f64 + base_px[i * 4 + 1].to_f64 + base_px[i * 4 + 2].to_f64 } / (base_px.size // 4)
      comp_luma = (0...(comp_px.size // 4)).sum { |i| comp_px[i * 4].to_f64 + comp_px[i * 4 + 1].to_f64 + comp_px[i * 4 + 2].to_f64 } / (comp_px.size // 4)
      comp_luma.should be > base_luma + 400.0
    end

    it "supports #define macros, helper functions, float2x2/mul, noise samplers, and tex3D on CPU" do
      src = <<-HLSL
        #define BOOST 0.5
        #define SAT(x) saturate(x)

        float3 helper_tint(float2 p) {
          float2x2 rot = float2x2(0.0, -1.0, 1.0, 0.0);
          float2 rp = mul(rot, p);
          return float3(abs(rp.x), abs(rp.y), BOOST);
        }

        shader_body {
          float1 s = 1.0;
          float3 n2 = tex2D(sampler_noise_lq, uv * 4.0 + rand_frame.xy).xyz;
          float3 n3 = tex3D(sampler_noisevol_lq, float3(uv, time * 0.1)).xyz;
          float3 pw = tex2D(sampler_pw_main, uv).xyz;
          float3 fc = tex2D(sampler_fc_main, uv).xyz;
          float d = ddx(uv.x) + ddy(uv.y);
          ret = SAT(helper_tint(uv - 0.5) * s + (n2 + n3) * 0.2 + (pw + fc) * 0.1 + d);
        }
      HLSL

      prog = Milkdrop::Shader.compile(src)
      prog.empty?.should be_false
      prog.uses_noise?.should be_true

      buf = Bytes.new(16 * 16 * 4, 64_u8)
      env = Milkdrop::Shader::SampleEnv.new(buf, 16, 16, true)
      res = prog.eval_pixel(env, 0.75_f32, 0.25_f32, 0.75_f32, 0.25_f32, 0.5_f32, 0.0_f32)
      res.x.should be > 0.1_f32
      res.z.should be > 0.4_f32
      res.x.should be <= 1.0_f32
      res.y.should be <= 1.0_f32
      res.z.should be <= 1.0_f32
    end
  end

  describe Milkdrop::GpuShader do
    it "transpiles warp_ and comp_ HLSL shaders to both GLSL 330 and MSL with blur, noise, #define, and helpers" do
      warp_src = <<-HLSL
        #define SCALE 0.92
        #define GAIN(x) ((x) * 1.1)

        float2 spin(float2 p) {
          float2x2 m = float2x2(0.0, -1.0, 1.0, 0.0);
          return mul(m, p);
        }

        shader_body {
          float sample = lum(GetPixel(uv));
          float mod = frac(sample * 2.0);
          float2 dither_uv = uv_orig * texsize.xy * texsize_noise_lq.zw + rand_frame.xy;
          float3 n = tex2D(sampler_noise_lq, dither_uv).xyz;
          float3 v = tex3D(sampler_noisevol_lq, float3(uv, time * 0.05)).xyz;
          float3 c = tex2D(sampler_pw_main, uv + spin(uv_orig - 0.5) * 0.01).xyz;
          ret = GAIN(lerp(c, GetBlur1(uv), 0.25) * SCALE + (n + v - 1.0) * 0.05 + mod * 0.01);
          ret = pow(ret, float3(0.9, 0.8, 0.7));
          ret = saturate(ret);
        }
      HLSL

      compiled = Milkdrop::GpuShader.compile(warp_src, is_warp: true, name: "test_warp")
      compiled.should_not be_nil
      sh = compiled.not_nil!

      sh.is_warp?.should be_true
      sh.uses_blur1?.should be_true
      sh.uses_blur2?.should be_false
      sh.uses_blur3?.should be_false
      sh.uses_blur?.should be_true
      sh.uses_noise?.should be_true

      # Verify GLSL 330 core output
      sh.glsl.should contain("#version 330 core")
      sh.glsl.should contain("garnet_block4")
      sh.glsl.should contain("garnet_sampler0")
      sh.glsl.should contain("garnet_sampler1")
      sh.glsl.should contain("garnet_sampler5")
      sh.glsl.should contain("md_blur1")
      sh.glsl.should contain("md_noise2d")
      sh.glsl.should contain("md_noise3d")
      sh.glsl.should contain("md_tex_pw_main")
      sh.glsl.should contain("md_v_sample")
      sh.glsl.should contain("md_v_mod")
      sh.glsl.should contain("0.92")

      # Verify Metal Shading Language (MSL) output
      sh.metal.should contain("#include <metal_stdlib>")
      sh.metal.should contain("fragment float4 milkdrop_fragment")
      sh.metal.should contain("texture(0)")
      sh.metal.should contain("texture(1)")
      sh.metal.should contain("texture(5)")
      sh.metal.should contain("buffer(4)")
      sh.metal.should contain("md_blur1")
      sh.metal.should contain("md_noise2d")
      sh.metal.should contain("md_noise3d")
      sh.metal.should contain("md_v_sample")

      # Verify Fragment2D, CanvasShader2D, UniformPacker, and CanvasShaderPass integration
      sh.fragment.parameter_size.should eq(Milkdrop::GpuShader::PARAM_BYTE_SIZE)
      sh.fragment.metal_function.should eq("milkdrop_fragment")
      sh.to_canvas_shader.name.should eq("test_warp")

      packer = Milkdrop::GpuShader::UniformPacker.new
      params = packer.pack(
        time: 1.5_f32, frame: 90.0_f32, fps: 60.0_f32, progress: 0.25_f32,
        bass: 1.1_f32, mid: 0.8_f32, treb: 0.6_f32,
        bass_att: 1.0_f32, mid_att: 0.7_f32, treb_att: 0.5_f32,
        aspect_x: 1.0_f32, aspect_y: 0.5625_f32,
        width: 1280.0_f32, height: 720.0_f32,
        roam_cos: {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32},
        roam_sin: {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32},
        slow_roam_cos: {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32},
        slow_roam_sin: {0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32},
        hue_shader: {1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32},
        rand_frame: {0.1_f32, 0.2_f32, 0.3_f32, 0.4_f32},
        rand_preset: {0.5_f32, 0.6_f32, 0.7_f32, 0.8_f32},
        q: Slice(Float32).new(32, 0.25_f32),
        tex_wrap: true, decay: 0.96_f32, is_warp: true,
      )
      params.size.should eq(Milkdrop::GpuShader::PARAM_BYTE_SIZE)
      pass = sh.pass(params)
      pass.parameter_bytes.size.should eq(Milkdrop::GpuShader::PARAM_BYTE_SIZE)
    end

    it "tracks blur2/blur3 usage on comp_ shaders and returns nil for blank source" do
      comp_src = <<-HLSL
        shader_body {
          float3 b = GetBlur2(uv) + GetBlur3(uv);
          float3 c = tex2D(sampler_fc_main, uv).xyz;
          ret = saturate(c + b * 0.5);
        }
      HLSL

      compiled = Milkdrop::GpuShader.compile(comp_src, is_warp: false)
      compiled.should_not be_nil
      sh = compiled.not_nil!
      sh.is_warp?.should be_false
      sh.uses_blur1?.should be_false
      sh.uses_blur2?.should be_true
      sh.uses_blur3?.should be_true
      sh.uses_blur?.should be_true

      Milkdrop::GpuShader.compile("", is_warp: true).should be_nil
      Milkdrop::GpuShader.blur_downsample_fragment.parameter_size.should eq(16)
    end
  end

  describe Milkdrop::AudioAnalyzer do
    it "computes bass energy and non-zero spectrum bands from a 120 Hz tone" do
      analyzer = Milkdrop::AudioAnalyzer.new
      pcm = Slice(Float32).new(1024 * 2)
      1024.times do |i|
        v = Math.sin(2.0 * Math::PI * 120.0 * i / 48_000.0).to_f32
        pcm[i * 2] = v
        pcm[i * 2 + 1] = v
      end
      analyzer.push_stereo(pcm, 1024)
      analyzer.analyze(1.0 / 60.0)
      analyzer.bass.should be > 0.05_f32
      analyzer.energy.should be > 0.01_f32
    end
  end

  describe Milkdrop::StreamVisualizer do
    it "renders all built-in .milk presets and externally loaded IO presets into a Garnet texture" do
      io = make_test_wav_io(0.5, 120.0)
      sv = Milkdrop::StreamVisualizer.open(io, width: 128, height: 72, auto_cycle: false)

      sv.visualizer.presets.size.should eq(6)
      sv.visualizer.presets.size.times do
        pcm = sv.advance(1.0 / 60.0)
        pcm.size.should be > 0
        sv.next_preset
      end

      # Load a custom .milk preset from an IO at runtime
      custom_io = IO::Memory.new("[preset00]\nfDecay=0.95\nzoom=1.04\nper_frame_1=rot=0.03*sin(time);\n")
      loaded = sv.load_io(custom_io, name: "Custom Stream")
      loaded.name.should eq("Custom Stream")
      sv.advance(1.0 / 60.0)

      sv.texture.width.should eq(128)
      sv.texture.height.should eq(72)
      sv.visualizer.pixels.any? { |b| b > 0_u8 }.should be_true
    end
  end

  describe Milkdrop::Repository do
    it "parses GitHub tree listings into PresetEntry records with encoded raw download URLs" do
      sample_tree = %({"tree":[
        {"path":"README.md","type":"blob"},
        {"path":"Presets/Geiss - Cosmic Dust.milk","type":"blob"},
        {"path":"Presets/Rovastar - Solar Flare.milk","type":"blob"},
        {"path":"Presets","type":"tree"}
      ]})

      repo = Milkdrop::Repository::CREAM_OF_THE_CROP
      entries = Milkdrop::Repository.parse_tree_json(sample_tree, repo)
      entries.size.should eq(2)
      entries[0].name.should eq("Geiss - Cosmic Dust")
      entries[0].download_url.should eq("https://raw.githubusercontent.com/projectM-visualizer/presets-cream-of-the-crop/master/Presets/Geiss%20-%20Cosmic%20Dust.milk")

      filtered = Milkdrop::Repository.parse_tree_json(sample_tree, repo, filter: "solar")
      filtered.size.should eq(1)
      filtered[0].name.should eq("Rovastar - Solar Flare")

      # Lazy PresetIterator cycles through entries on demand (with shuffle & loop)
      fetched = [] of String
      iter = Milkdrop::PresetIterator.new(
        Milkdrop::Repository.new,
        repo,
        shuffle: true,
        loop: true,
        rng: Random.new(7),
        entries: entries,
        fetcher: ->(e : Milkdrop::PresetEntry) {
          fetched << e.name
          Milkdrop::Preset.parse("[preset00]\nfDecay=0.95\n", name: e.name)
        },
      )
      fetched.empty?.should be_true
      first = iter.next.as(Milkdrop::Preset)
      second = iter.next.as(Milkdrop::Preset)
      third = iter.next.as(Milkdrop::Preset)
      fetched.size.should eq(3)
      {first.name, second.name}.to_a.sort.should eq(["Geiss - Cosmic Dust", "Rovastar - Solar Flare"])
      third.name.should_not be_empty
    end
  end
end
