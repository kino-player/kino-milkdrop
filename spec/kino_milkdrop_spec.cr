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
