module Milkdrop
  # Configuration for one of MilkDrop's 4 custom waves (`wavecode_0_*`..`3`).
  class CustomWaveDef
    property enabled : Bool = false
    property samples : Int32 = 512
    property sep : Int32 = 0
    property spectrum : Bool = false
    property use_dots : Bool = false
    property draw_thick : Bool = false
    property additive : Bool = false
    property scaling : Float64 = 1.0
    property smoothing : Float64 = 0.5
    property r : Float64 = 1.0
    property g : Float64 = 1.0
    property b : Float64 = 1.0
    property a : Float64 = 1.0
    property init_code : String = ""
    property per_frame_code : String = ""
    property per_point_code : String = ""
  end

  # Configuration for one of MilkDrop's 4 custom shapes (`shapecode_0_*`..`3`).
  class CustomShapeDef
    property enabled : Bool = false
    property sides : Int32 = 4
    property additive : Bool = false
    property thick_outline : Bool = false
    property textured : Bool = false
    property num_inst : Int32 = 1
    property x : Float64 = 0.5
    property y : Float64 = 0.5
    property rad : Float64 = 0.1
    property ang : Float64 = 0.0
    property r : Float64 = 1.0
    property g : Float64 = 0.0
    property b : Float64 = 0.0
    property a : Float64 = 1.0
    property r2 : Float64 = 0.0
    property g2 : Float64 = 1.0
    property b2 : Float64 = 0.0
    property a2 : Float64 = 0.0
    property border_r : Float64 = 1.0
    property border_g : Float64 = 1.0
    property border_b : Float64 = 1.0
    property border_a : Float64 = 0.1
    property init_code : String = ""
    property per_frame_code : String = ""
  end

  # Represents a parsed MilkDrop `.milk` preset (Winamp MilkDrop 1/2/3 & projectM format).
  class Preset
    property name : String
    property path : String?

    # Core feedback / motion parameters
    property decay : Float64 = 0.98
    property gamma_adj : Float64 = 1.0
    property video_echo_zoom : Float64 = 1.0
    property video_echo_alpha : Float64 = 0.0
    property video_echo_orientation : Int32 = 0
    property zoom : Float64 = 1.0
    property zoomexp : Float64 = 1.0
    property rot : Float64 = 0.0
    property cx : Float64 = 0.5
    property cy : Float64 = 0.5
    property dx : Float64 = 0.0
    property dy : Float64 = 0.0
    property sx : Float64 = 1.0
    property sy : Float64 = 1.0
    property warp : Float64 = 0.01
    property warp_anim_speed : Float64 = 1.0
    property warp_scale : Float64 = 1.0

    # Built-in waveform parameters
    property wave_mode : Int32 = 0
    property wave_alpha : Float64 = 0.8
    property wave_scale : Float64 = 1.0
    property wave_smoothing : Float64 = 0.75
    property wave_param : Float64 = 0.0
    property wave_dots : Bool = false
    property wave_thick : Bool = false
    property additive_waves : Bool = false
    property mod_wave_alpha_by_volume : Bool = false
    property mod_wave_alpha_start : Float64 = 0.75
    property mod_wave_alpha_end : Float64 = 0.95
    property maximize_wave_color : Bool = false
    property wave_r : Float64 = 1.0
    property wave_g : Float64 = 1.0
    property wave_b : Float64 = 1.0
    property wave_x : Float64 = 0.5
    property wave_y : Float64 = 0.5

    # Borders & post-processing
    property ob_size : Float64 = 0.01
    property ob_r : Float64 = 0.0
    property ob_g : Float64 = 0.0
    property ob_b : Float64 = 0.0
    property ob_a : Float64 = 0.0
    property ib_size : Float64 = 0.01
    property ib_r : Float64 = 0.25
    property ib_g : Float64 = 0.25
    property ib_b : Float64 = 0.25
    property ib_a : Float64 = 0.0
    property invert : Bool = false
    property solarize : Bool = false
    property darken_center : Bool = false
    property brighten : Bool = false
    property darken : Bool = false
    property tex_wrap : Bool = true

    # Equations & Shaders
    property per_frame_init_code : String = ""
    property per_frame_code : String = ""
    property per_pixel_code : String = ""
    property warp_shader_code : String = ""
    property comp_shader_code : String = ""

    # Custom waves (0..3) and custom shapes (0..3)
    getter custom_waves : Array(CustomWaveDef)
    getter custom_shapes : Array(CustomShapeDef)

    def initialize(@name : String = "Untitled", @path : String? = nil)
      @custom_waves = Array.new(4) { CustomWaveDef.new }
      @custom_shapes = Array.new(4) { CustomShapeDef.new }
    end

    def self.from_file(path : String) : Preset
      name = File.basename(path, File.extname(path))
      File.open(path, "r") { |io| from_io(io, name: name, path: path) }
    end

    def self.from_io(io : IO, *, name : String = "Untitled", path : String? = nil) : Preset
      parse(io.gets_to_end, name: name, path: path)
    end

    def self.load_directory(dir : String) : Array(Preset)
      return [] of Preset unless Dir.exists?(dir)
      paths = Dir.glob(File.join(dir, "**", "*.milk")).sort!
      presets = [] of Preset
      paths.each do |p|
        begin
          presets << from_file(p)
        rescue
          # Skip malformed files
        end
      end
      presets
    end

    # Parses standard `.milk` INI-style preset text.
    def self.parse(content : String, *, name : String = "Untitled", path : String? = nil) : Preset
      preset = new(name: name, path: path)

      pf_init_lines = [] of Tuple(Int32, String)
      pf_lines = [] of Tuple(Int32, String)
      pp_lines = [] of Tuple(Int32, String)
      warp_lines = [] of Tuple(Int32, String)
      comp_lines = [] of Tuple(Int32, String)
      wave_init_lines = Array.new(4) { [] of Tuple(Int32, String) }
      wave_pf_lines = Array.new(4) { [] of Tuple(Int32, String) }
      wave_pp_lines = Array.new(4) { [] of Tuple(Int32, String) }
      shape_init_lines = Array.new(4) { [] of Tuple(Int32, String) }
      shape_pf_lines = Array.new(4) { [] of Tuple(Int32, String) }

      content.each_line do |raw_line|
        line = raw_line.strip
        next if line.empty? || line.starts_with?('[') || line.starts_with?("//") || line.starts_with?('#')

        eq = line.index('=')
        next unless eq
        key = line[0...eq].strip
        val = line[(eq + 1)..].strip
        # MilkDrop 2 prefixes shader/code lines with a leading backtick
        val = val.lchop('`') if val.starts_with?('`')

        # Numbered equation & shader lines
        if key.starts_with?("per_frame_init_")
          if n = key[15..].to_i?
            pf_init_lines << {n, val}
          end
          next
        elsif key.starts_with?("per_frame_")
          if n = key[10..].to_i?
            pf_lines << {n, val}
          end
          next
        elsif key.starts_with?("per_pixel_")
          if n = key[10..].to_i?
            pp_lines << {n, val}
          end
          next
        elsif key.starts_with?("warp_")
          if n = key[5..].to_i?
            warp_lines << {n, val}
            next
          end
        elsif key.starts_with?("comp_")
          if n = key[5..].to_i?
            comp_lines << {n, val}
            next
          end
        elsif key.starts_with?("wavecode_")
          apply_wavecode(preset, key, val)
          next
        elsif key.starts_with?("shapecode_")
          apply_shapecode(preset, key, val)
          next
        elsif key.starts_with?("wave_")
          # wave_0_init1, wave_0_per_frame1, wave_0_per_point1
          if parse_indexed_code(key, "wave_", wave_init_lines, wave_pf_lines, wave_pp_lines, val)
            next
          end
        elsif key.starts_with?("shape_")
          # shape_0_init1, shape_0_per_frame1
          if parse_indexed_code(key, "shape_", shape_init_lines, shape_pf_lines, nil, val)
            next
          end
        end

        apply_scalar(preset, key, val)
      end

      preset.per_frame_init_code = join_code(pf_init_lines)
      preset.per_frame_code = join_code(pf_lines)
      preset.per_pixel_code = join_code(pp_lines)
      preset.warp_shader_code = join_code(warp_lines)
      preset.comp_shader_code = join_code(comp_lines)

      4.times do |i|
        preset.custom_waves[i].init_code = join_code(wave_init_lines[i])
        preset.custom_waves[i].per_frame_code = join_code(wave_pf_lines[i])
        preset.custom_waves[i].per_point_code = join_code(wave_pp_lines[i])
        preset.custom_shapes[i].init_code = join_code(shape_init_lines[i])
        preset.custom_shapes[i].per_frame_code = join_code(shape_pf_lines[i])
      end

      preset
    end

    private def self.join_code(lines : Array(Tuple(Int32, String))) : String
      return "" if lines.empty?
      lines.sort_by!(&.[0])
      lines.map(&.[1]).join('\n')
    end

    private def self.parse_bool(val : String) : Bool
      (val.to_f64? || 0.0).abs >= 0.5
    end

    private def self.parse_indexed_code(
      key : String,
      prefix : String,
      init_arr : Array(Array(Tuple(Int32, String))),
      pf_arr : Array(Array(Tuple(Int32, String))),
      pp_arr : Array(Array(Tuple(Int32, String)))?,
      val : String,
    ) : Bool
      rest = key[prefix.size..]
      return false if rest.size < 3 || rest[1] != '_'
      idx = rest[0].to_i?
      return false unless idx && idx >= 0 && idx < 4
      sub = rest[2..]
      if sub.starts_with?("init")
        if n = sub[4..].lchop('_').to_i?
          init_arr[idx] << {n, val}
          return true
        end
      elsif sub.starts_with?("per_frame")
        if n = sub[9..].lchop('_').to_i?
          pf_arr[idx] << {n, val}
          return true
        end
      elsif pp_arr && sub.starts_with?("per_point")
        if n = sub[9..].lchop('_').to_i?
          pp_arr[idx] << {n, val}
          return true
        end
      end
      false
    end

    private def self.apply_wavecode(preset : Preset, key : String, val : String) : Nil
      # wavecode_0_enabled
      rest = key[9..]
      return if rest.size < 3 || rest[1] != '_'
      idx = rest[0].to_i?
      return unless idx && idx >= 0 && idx < 4
      w = preset.custom_waves[idx]
      prop = rest[2..]
      f = val.to_f64? || 0.0
      case prop
      when "enabled"    then w.enabled = parse_bool(val)
      when "samples"    then w.samples = f.to_i.clamp(8, 512)
      when "sep"        then w.sep = f.to_i
      when "bSpectrum"  then w.spectrum = parse_bool(val)
      when "bUseDots"   then w.use_dots = parse_bool(val)
      when "bDrawThick" then w.draw_thick = parse_bool(val)
      when "bAdditive"  then w.additive = parse_bool(val)
      when "scaling"    then w.scaling = f
      when "smoothing"  then w.smoothing = f
      when "r"          then w.r = f
      when "g"          then w.g = f
      when "b"          then w.b = f
      when "a"          then w.a = f
      end
    end

    private def self.apply_shapecode(preset : Preset, key : String, val : String) : Nil
      rest = key[10..]
      return if rest.size < 3 || rest[1] != '_'
      idx = rest[0].to_i?
      return unless idx && idx >= 0 && idx < 4
      s = preset.custom_shapes[idx]
      prop = rest[2..]
      f = val.to_f64? || 0.0
      case prop
      when "enabled"      then s.enabled = parse_bool(val)
      when "sides"        then s.sides = f.to_i.clamp(3, 64)
      when "additive"     then s.additive = parse_bool(val)
      when "thickOutline" then s.thick_outline = parse_bool(val)
      when "textured"     then s.textured = parse_bool(val)
      when "num_inst"     then s.num_inst = f.to_i.clamp(1, 64)
      when "x"            then s.x = f
      when "y"            then s.y = f
      when "rad"          then s.rad = f
      when "ang"          then s.ang = f
      when "r"            then s.r = f
      when "g"            then s.g = f
      when "b"            then s.b = f
      when "a"            then s.a = f
      when "r2"           then s.r2 = f
      when "g2"           then s.g2 = f
      when "b2"           then s.b2 = f
      when "a2"           then s.a2 = f
      when "border_r"     then s.border_r = f
      when "border_g"     then s.border_g = f
      when "border_b"     then s.border_b = f
      when "border_a"     then s.border_a = f
      end
    end

    private def self.apply_scalar(preset : Preset, key : String, val : String) : Nil
      f = val.to_f64? || 0.0
      case key
      when "fDecay", "decay"       then preset.decay = f.clamp(0.0, 1.0)
      when "fGammaAdj", "gamma"    then preset.gamma_adj = f.clamp(0.2, 4.0)
      when "fVideoEchoZoom"        then preset.video_echo_zoom = f
      when "fVideoEchoAlpha"       then preset.video_echo_alpha = f.clamp(0.0, 1.0)
      when "nVideoEchoOrientation" then preset.video_echo_orientation = f.to_i
      when "zoom"                  then preset.zoom = f
      when "zoomexp"               then preset.zoomexp = f
      when "rot"                   then preset.rot = f
      when "cx"                    then preset.cx = f
      when "cy"                    then preset.cy = f
      when "dx"                    then preset.dx = f
      when "dy"                    then preset.dy = f
      when "sx"                    then preset.sx = f
      when "sy"                    then preset.sy = f
      when "warp"                  then preset.warp = f
      when "fWarpAnimSpeed"        then preset.warp_anim_speed = f
      when "fWarpScale"            then preset.warp_scale = f
      when "nWaveMode"             then preset.wave_mode = f.to_i
      when "fWaveAlpha"            then preset.wave_alpha = f.clamp(0.0, 1.0)
      when "fWaveScale"            then preset.wave_scale = f
      when "fWaveSmoothing"        then preset.wave_smoothing = f
      when "fWaveParam"            then preset.wave_param = f
      when "bWaveDots"             then preset.wave_dots = parse_bool(val)
      when "bWaveThick"            then preset.wave_thick = parse_bool(val)
      when "bAdditiveWaves"        then preset.additive_waves = parse_bool(val)
      when "bModWaveAlphaByVolume" then preset.mod_wave_alpha_by_volume = parse_bool(val)
      when "fModWaveAlphaStart"    then preset.mod_wave_alpha_start = f
      when "fModWaveAlphaEnd"      then preset.mod_wave_alpha_end = f
      when "bMaximizeWaveColor"    then preset.maximize_wave_color = parse_bool(val)
      when "wave_r"                then preset.wave_r = f
      when "wave_g"                then preset.wave_g = f
      when "wave_b"                then preset.wave_b = f
      when "wave_x"                then preset.wave_x = f
      when "wave_y"                then preset.wave_y = f
      when "ob_size"               then preset.ob_size = f
      when "ob_r"                  then preset.ob_r = f
      when "ob_g"                  then preset.ob_g = f
      when "ob_b"                  then preset.ob_b = f
      when "ob_a"                  then preset.ob_a = f
      when "ib_size"               then preset.ib_size = f
      when "ib_r"                  then preset.ib_r = f
      when "ib_g"                  then preset.ib_g = f
      when "ib_b"                  then preset.ib_b = f
      when "ib_a"                  then preset.ib_a = f
      when "bInvert"               then preset.invert = parse_bool(val)
      when "bSolarize"             then preset.solarize = parse_bool(val)
      when "bDarkenCenter"         then preset.darken_center = parse_bool(val)
      when "bBrighten"             then preset.brighten = parse_bool(val)
      when "bDarken"               then preset.darken = parse_bool(val)
      when "bTexWrap"              then preset.tex_wrap = parse_bool(val)
      end
    end

    # Built-in presets defined in genuine `.milk` format.
    def self.builtins : Array(Preset)
      [
        parse(MILK_NEBULA_VORTEX, name: "Nebula Vortex"),
        parse(MILK_LIQUID_KALEIDOSCOPE, name: "Liquid Kaleidoscope"),
        parse(MILK_PRISM_HORIZON, name: "Prism Horizon"),
        parse(MILK_SOLARIS_PULSE, name: "Solaris Pulse"),
        parse(MILK_HYPERSPACE_TUNNEL, name: "Hyperspace Tunnel"),
        parse(MILK_NEON_MANDALA, name: "Neon Mandala"),
      ]
    end

    MILK_NEBULA_VORTEX = <<-MILK
      [preset00]
      fDecay=0.955
      fGammaAdj=1.15
      fVideoEchoZoom=1.02
      fVideoEchoAlpha=0.25
      nVideoEchoOrientation=1
      nWaveMode=0
      bAdditiveWaves=1
      bWaveThick=1
      fWaveAlpha=0.9
      fWaveScale=1.25
      fWarpAnimSpeed=1.4
      fWarpScale=1.8
      zoom=1.025
      rot=0.015
      cx=0.5
      cy=0.5
      warp=0.18
      wave_r=0.5
      wave_g=0.5
      wave_b=0.9
      per_frame_1=wave_r = 0.55 + 0.45 * sin(time * 0.9 + bass * 0.6);
      per_frame_2=wave_g = 0.50 + 0.45 * sin(time * 1.3 + 2.09);
      per_frame_3=wave_b = 0.60 + 0.40 * sin(time * 1.1 + 4.18);
      per_frame_4=rot = 0.014 + 0.025 * sin(time * 0.45) + 0.012 * (bass - mid);
      per_frame_5=zoom = 1.018 + 0.028 * max(0, bass - 0.8);
      per_frame_6=cx = 0.5 + 0.08 * sin(time * 0.37);
      per_frame_7=cy = 0.5 + 0.08 * cos(time * 0.43);
      per_pixel_1=zoom = zoom + 0.03 * sin(rad * 6.0 - time * 2.5) * bass * 0.4;
      per_pixel_2=rot = rot + 0.025 * cos(rad * 4.0 + time * 1.4);
      shapecode_0_enabled=1
      shapecode_0_sides=32
      shapecode_0_additive=1
      shapecode_0_x=0.5
      shapecode_0_y=0.5
      shapecode_0_rad=0.16
      shapecode_0_r=0.4
      shapecode_0_g=0.8
      shapecode_0_b=1.0
      shapecode_0_a=0.35
      shapecode_0_r2=0.9
      shapecode_0_g2=0.2
      shapecode_0_b2=0.8
      shapecode_0_a2=0.0
      shape_0_per_frame1=rad = 0.10 + 0.14 * min(1.8, bass);
      shape_0_per_frame2=r = 0.5 + 0.5 * sin(time * 0.8);
      shape_0_per_frame3=g = 0.5 + 0.5 * sin(time * 1.1 + 2.0);
      shape_0_per_frame4=b = 0.5 + 0.5 * sin(time * 0.7 + 4.0);
    MILK

    MILK_LIQUID_KALEIDOSCOPE = <<-MILK
      [preset00]
      fDecay=0.96
      fGammaAdj=1.1
      fVideoEchoZoom=1.005
      fVideoEchoAlpha=0.45
      nVideoEchoOrientation=3
      nWaveMode=5
      bAdditiveWaves=1
      bWaveThick=1
      fWaveAlpha=0.85
      fWaveScale=1.15
      zoom=1.012
      rot=0.02
      warp=0.25
      fWarpAnimSpeed=1.6
      fWarpScale=2.2
      per_frame_1=wave_r = 0.55 + 0.45 * sin(time * 1.1);
      per_frame_2=wave_g = 0.55 + 0.45 * sin(time * 0.8 + 2.1);
      per_frame_3=wave_b = 0.55 + 0.45 * sin(time * 1.4 + 4.2);
      per_frame_4=rot = 0.025 * sin(time * 0.55) + 0.015 * treb;
      per_frame_5=zoom = 1.01 + 0.03 * bass;
      per_pixel_1=rot = rot + 0.05 * sin(ang * 6.0 + time * 1.8) * (0.4 + 0.6 * rad);
      per_pixel_2=zoom = zoom + 0.04 * cos(ang * 6.0 - rad * 5.0 + time * 2.0);
      wavecode_0_enabled=1
      wavecode_0_samples=256
      wavecode_0_bDrawThick=1
      wavecode_0_bAdditive=1
      wavecode_0_r=1.0
      wavecode_0_g=0.4
      wavecode_0_b=0.9
      wavecode_0_a=0.85
      wave_0_per_frame1=r = 0.6 + 0.4 * sin(time * 1.3);
      wave_0_per_frame2=g = 0.6 + 0.4 * sin(time * 0.9 + 2.1);
      wave_0_per_frame3=b = 0.6 + 0.4 * sin(time * 1.7 + 4.2);
      wave_0_per_point1=a_ang = sample * 6.283185 * 3.0 + time * 1.4;
      wave_0_per_point2=rr = 0.22 + 0.14 * sin(a_ang * 2.0 + time) + value1 * 0.28;
      wave_0_per_point3=x = 0.5 + cos(a_ang) * rr * aspecty;
      wave_0_per_point4=y = 0.5 + sin(a_ang) * rr;
    MILK

    MILK_PRISM_HORIZON = <<-MILK
      [preset00]
      fDecay=0.945
      fGammaAdj=1.2
      nWaveMode=6
      bAdditiveWaves=1
      bWaveThick=1
      fWaveAlpha=0.95
      fWaveScale=1.35
      zoom=1.015
      dy=-0.008
      warp=0.08
      ob_size=0.006
      ob_r=0.2
      ob_g=0.6
      ob_b=1.0
      ob_a=0.25
      per_frame_1=wave_r = 0.5 + 0.5 * sin(time * 0.7);
      per_frame_2=wave_g = 0.5 + 0.5 * sin(time * 1.0 + 2.09);
      per_frame_3=wave_b = 0.5 + 0.5 * sin(time * 1.3 + 4.18);
      per_frame_4=wave_y = 0.5 + 0.10 * sin(time * 0.6);
      per_frame_5=dy = -0.006 - 0.012 * bass;
      per_frame_6=dx = 0.006 * sin(time * 0.5);
      per_pixel_1=dy = dy - 0.015 * abs(x - 0.5) * (0.5 + mid);
      per_pixel_2=zoom = 1.01 + 0.025 * (1.0 - abs(y - 0.5));
      wavecode_0_enabled=1
      wavecode_0_samples=128
      wavecode_0_bSpectrum=1
      wavecode_0_bDrawThick=1
      wavecode_0_bAdditive=1
      wavecode_0_a=0.9
      wave_0_per_point1=x = sample;
      wave_0_per_point2=y = 0.78 - min(0.55, value1 * 0.55);
      wave_0_per_point3=r = 0.5 + 0.5 * sin(sample * 5.0 + time * 1.5);
      wave_0_per_point4=g = 0.5 + 0.5 * sin(sample * 5.0 + time * 1.5 + 2.1);
      wave_0_per_point5=b = 0.5 + 0.5 * sin(sample * 5.0 + time * 1.5 + 4.2);
    MILK

    MILK_SOLARIS_PULSE = <<-MILK
      [preset00]
      fDecay=0.95
      fGammaAdj=1.15
      fVideoEchoZoom=1.04
      fVideoEchoAlpha=0.28
      nVideoEchoOrientation=0
      nWaveMode=0
      bAdditiveWaves=1
      bWaveThick=1
      fWaveAlpha=0.9
      fWaveScale=1.1
      zoom=1.035
      rot=0.008
      warp=0.14
      per_frame_1=q1 = 0.5 + 0.5 * sin(time * 0.6);
      per_frame_2=wave_r = 1.0;
      per_frame_3=wave_g = 0.45 + 0.45 * sin(time * 1.2 + bass);
      per_frame_4=wave_b = 0.20 + 0.45 * cos(time * 0.9);
      per_frame_5=zoom = 1.02 + 0.045 * max(0, bass - 0.6);
      per_frame_6=rot = 0.01 * sin(time * 0.7);
      per_pixel_1=zoom = zoom + 0.04 * sin(rad * 10.0 - time * 3.5);
      shapecode_0_enabled=1
      shapecode_0_sides=6
      shapecode_0_additive=1
      shapecode_0_thickOutline=1
      shapecode_0_x=0.5
      shapecode_0_y=0.5
      shapecode_0_rad=0.22
      shapecode_0_r=1.0
      shapecode_0_g=0.75
      shapecode_0_b=0.2
      shapecode_0_a=0.55
      shapecode_0_r2=1.0
      shapecode_0_g2=0.15
      shapecode_0_b2=0.05
      shapecode_0_a2=0.0
      shapecode_0_border_r=1.0
      shapecode_0_border_g=0.9
      shapecode_0_border_b=0.4
      shapecode_0_border_a=0.75
      shape_0_per_frame1=ang = time * 0.9;
      shape_0_per_frame2=rad = 0.14 + 0.16 * min(1.8, bass);
      shapecode_1_enabled=1
      shapecode_1_sides=6
      shapecode_1_additive=1
      shapecode_1_x=0.5
      shapecode_1_y=0.5
      shapecode_1_rad=0.12
      shapecode_1_r=0.3
      shapecode_1_g=0.85
      shapecode_1_b=1.0
      shapecode_1_a=0.45
      shapecode_1_r2=0.1
      shapecode_1_g2=0.3
      shapecode_1_b2=1.0
      shapecode_1_a2=0.0
      shape_1_per_frame1=ang = -time * 1.4;
      shape_1_per_frame2=rad = 0.08 + 0.12 * min(1.8, treb);
    MILK

    MILK_HYPERSPACE_TUNNEL = <<-MILK
      [preset00]
      fDecay=0.965
      fGammaAdj=1.18
      nWaveMode=1
      bAdditiveWaves=1
      bWaveThick=1
      fWaveAlpha=0.85
      fWaveScale=1.3
      zoom=1.06
      rot=0.022
      warp=0.12
      per_frame_1=wave_r = 0.35 + 0.65 * abs(sin(time * 0.8));
      per_frame_2=wave_g = 0.55 + 0.45 * abs(sin(time * 1.1 + 1.5));
      per_frame_3=wave_b = 0.85 + 0.15 * sin(time * 0.6);
      per_frame_4=cx = 0.5 + 0.14 * sin(time * 0.52);
      per_frame_5=cy = 0.5 + 0.14 * cos(time * 0.41);
      per_frame_6=rot = 0.02 * cos(time * 0.35) + 0.015 * (treb - bass);
      per_pixel_1=zoom = 1.03 + 0.06 * rad + 0.025 * sin(ang * 8.0 + time * 3.0);
      per_pixel_2=rot = rot + 0.03 * (1.0 - rad);
      wavecode_0_enabled=1
      wavecode_0_samples=256
      wavecode_0_bDrawThick=1
      wavecode_0_bAdditive=1
      wave_0_per_point1=tt = sample * 6.283185;
      wave_0_per_point2=rr = 0.28 + 0.18 * value1 + 0.06 * sin(tt * 5.0 + time * 4.0);
      wave_0_per_point3=x = 0.5 + cos(tt + time) * rr * aspecty;
      wave_0_per_point4=y = 0.5 + sin(tt + time) * rr;
      wave_0_per_point5=r = 0.5 + 0.5 * sin(tt + time * 2.0);
      wave_0_per_point6=g = 0.5 + 0.5 * sin(tt + time * 2.0 + 2.1);
      wave_0_per_point7=b = 0.5 + 0.5 * sin(tt + time * 2.0 + 4.2);
      wave_0_per_point8=a = 0.85;
    MILK

    MILK_NEON_MANDALA = <<-MILK
      [preset00]
      fDecay=0.955
      fGammaAdj=1.12
      fVideoEchoZoom=1.01
      fVideoEchoAlpha=0.4
      nVideoEchoOrientation=2
      nWaveMode=0
      bAdditiveWaves=1
      fWaveAlpha=0.55
      fWaveScale=0.9
      zoom=1.015
      rot=0.01
      warp=0.22
      per_frame_1=wave_r = 0.6 + 0.4 * sin(time * 1.2);
      per_frame_2=wave_g = 0.3 + 0.5 * cos(time * 0.9);
      per_frame_3=wave_b = 0.7 + 0.3 * sin(time * 1.5 + 2.0);
      per_frame_4=zoom = 1.012 + 0.025 * mid;
      per_pixel_1=rot = 0.035 * sin(ang * 8.0 + time * 1.2) - 0.02 * rad;
      per_pixel_2=zoom = zoom + 0.03 * sin(rad * 8.0 - ang * 4.0 + time * 2.0);
      shapecode_0_enabled=1
      shapecode_0_sides=5
      shapecode_0_additive=1
      shapecode_0_thickOutline=1
      shapecode_0_num_inst=4
      shapecode_0_x=0.5
      shapecode_0_y=0.5
      shapecode_0_rad=0.14
      shapecode_0_border_a=0.8
      shape_0_per_frame1=k = instance * 1.570796 + time * 0.7;
      shape_0_per_frame2=dist = 0.18 + 0.10 * bass;
      shape_0_per_frame3=x = 0.5 + cos(k) * dist * aspecty;
      shape_0_per_frame4=y = 0.5 + sin(k) * dist;
      shape_0_per_frame5=ang = -k * 2.0;
      shape_0_per_frame6=rad = 0.07 + 0.07 * mid;
      shape_0_per_frame7=r = 0.5 + 0.5 * sin(k + time);
      shape_0_per_frame8=g = 0.5 + 0.5 * sin(k + time + 2.1);
      shape_0_per_frame9=b = 0.5 + 0.5 * sin(k + time + 4.2);
      shape_0_per_frame10=a = 0.5;
      shape_0_per_frame11=r2 = r; g2 = g; b2 = b; a2 = 0.0;
      shape_0_per_frame12=border_r = r; border_g = g; border_b = b;
    MILK
  end
end
