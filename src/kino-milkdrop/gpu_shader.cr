require "garnet-graphics"
require "./shader"

module Milkdrop
  # Transpiles MilkDrop 2 HLSL `warp_` and `comp_` shaders into GPU fragment
  # shaders (`Garnet::Graphics::Fragment2D` / `CanvasShader2D`) targeting both
  # **GLSL 330 core** (OpenGL) and **Metal Shading Language (MSL)** (macOS/iOS).
  #
  # Texture bindings (matching Garnet Draw2D pipeline):
  # - slot 0 (`image`):     `sampler_main` (previous frame for warp, current frame for comp)
  # - slot 1 (`maskImage`): `blur_atlas` (packed `blur1`, `blur2`, `blur3` pyramid)
  # - slot 5 (`auxImage`):  `noise_tex` (256×256 linear RGBA8 tileable noise)
  #
  # Uniform buffer (binding 4, `std140` = 21 × `float4` = 336 bytes):
  # Packs `time`, `frame`, `fps`, `progress`, `bass`, `mid`, `treb`,
  # `bass_att`, `mid_att`, `treb_att`, `aspect`, `texsize`, `roam_cos`,
  # `roam_sin`, `slow_roam_cos`, `slow_roam_sin`, `hue_shader`, `rand_frame`,
  # `rand_preset`, `q1..q32`, and flags (`tex_wrap`, `decay`, `is_warp`).
  module GpuShader
    PARAM_VEC4_COUNT = 21
    PARAM_BYTE_SIZE  = PARAM_VEC4_COUNT * 16 # 336 bytes (multiple of 16)

    PARAM_FIELDS = [
      Garnet::Graphics::ShaderField.new("u_time_frame_fps_prog", "float4", 0),
      Garnet::Graphics::ShaderField.new("u_audio", "float4", 16),
      Garnet::Graphics::ShaderField.new("u_audio_att", "float4", 32),
      Garnet::Graphics::ShaderField.new("u_aspect", "float4", 48),
      Garnet::Graphics::ShaderField.new("u_texsize", "float4", 64),
      Garnet::Graphics::ShaderField.new("u_roam_cos", "float4", 80),
      Garnet::Graphics::ShaderField.new("u_roam_sin", "float4", 96),
      Garnet::Graphics::ShaderField.new("u_slow_roam_cos", "float4", 112),
      Garnet::Graphics::ShaderField.new("u_slow_roam_sin", "float4", 128),
      Garnet::Graphics::ShaderField.new("u_hue_shader", "float4", 144),
      Garnet::Graphics::ShaderField.new("u_rand_frame", "float4", 160),
      Garnet::Graphics::ShaderField.new("u_rand_preset", "float4", 176),
      Garnet::Graphics::ShaderField.new("u_q1_4", "float4", 192),
      Garnet::Graphics::ShaderField.new("u_q5_8", "float4", 208),
      Garnet::Graphics::ShaderField.new("u_q9_12", "float4", 224),
      Garnet::Graphics::ShaderField.new("u_q13_16", "float4", 240),
      Garnet::Graphics::ShaderField.new("u_q17_20", "float4", 256),
      Garnet::Graphics::ShaderField.new("u_q21_24", "float4", 272),
      Garnet::Graphics::ShaderField.new("u_q25_28", "float4", 288),
      Garnet::Graphics::ShaderField.new("u_q29_32", "float4", 304),
      Garnet::Graphics::ShaderField.new("u_flags", "float4", 320),
    ]

    # Immutable compiled GPU MilkDrop shader holding both GLSL and MSL sources
    # and a cached `Garnet::Graphics::Fragment2D` (so GPU renderers cache the
    # compiled pipeline across frames with zero per-frame recompilation).
    class Compiled
      getter name : String
      getter glsl : String
      getter metal : String
      getter fragment : Garnet::Graphics::Fragment2D
      getter? uses_blur1 : Bool
      getter? uses_blur2 : Bool
      getter? uses_blur3 : Bool
      getter? uses_noise : Bool
      getter? is_warp : Bool

      def initialize(
        @name : String,
        @glsl : String,
        @metal : String,
        @uses_blur1 : Bool,
        @uses_blur2 : Bool,
        @uses_blur3 : Bool,
        @uses_noise : Bool,
        @is_warp : Bool,
      )
        @fragment = Garnet::Graphics::Fragment2D.custom(
          @name,
          glsl: @glsl,
          metal: @metal,
          metal_function: "milkdrop_fragment",
          parameter_size: PARAM_BYTE_SIZE,
          parameter_fields: PARAM_FIELDS,
        )
      end

      def uses_blur? : Bool
        @uses_blur1 || @uses_blur2 || @uses_blur3
      end

      # Builds a `Garnet::Graphics::CanvasShader2D` wrapping this shader's GLSL & MSL.
      def to_canvas_shader : Garnet::Graphics::CanvasShader2D
        Garnet::Graphics::CanvasShader2D.new(
          @name,
          glsl: @glsl,
          metal: @metal,
          metal_function: "milkdrop_fragment",
        )
      end

      # Builds a `Garnet::Graphics::CanvasShaderPass` bound to *params* and optional
      # *blur_atlas* (slot 1) and *noise_tex* (slot 5).
      def pass(
        params : Garnet::Graphics::ShaderParameters,
        *,
        blur_atlas : Garnet::Graphics::Texture? = nil,
        noise_tex : Garnet::Graphics::Texture? = nil,
      ) : Garnet::Graphics::CanvasShaderPass
        Garnet::Graphics::CanvasShaderPass.new(
          @fragment,
          params,
          secondary: blur_atlas,
          aux: noise_tex,
        )
      end
    end

    # Packs per-frame MilkDrop uniforms into a 336-byte `ShaderParameters` buffer
    # matching `PARAM_FIELDS` (std140 + Metal constant layout).
    struct UniformPacker
      @bytes : Bytes

      def initialize
        @bytes = Bytes.new(PARAM_BYTE_SIZE)
      end

      def pack(
        *,
        time : Float32,
        frame : Float32,
        fps : Float32,
        progress : Float32,
        bass : Float32,
        mid : Float32,
        treb : Float32,
        bass_att : Float32,
        mid_att : Float32,
        treb_att : Float32,
        aspect_x : Float32,
        aspect_y : Float32,
        width : Float32,
        height : Float32,
        roam_cos : Tuple(Float32, Float32, Float32, Float32),
        roam_sin : Tuple(Float32, Float32, Float32, Float32),
        slow_roam_cos : Tuple(Float32, Float32, Float32, Float32),
        slow_roam_sin : Tuple(Float32, Float32, Float32, Float32),
        hue_shader : Tuple(Float32, Float32, Float32, Float32),
        rand_frame : Tuple(Float32, Float32, Float32, Float32),
        rand_preset : Tuple(Float32, Float32, Float32, Float32),
        q : Indexable(Float32),
        tex_wrap : Bool,
        decay : Float32,
        is_warp : Bool,
      ) : Garnet::Graphics::ShaderParameters
        put4(0, time, frame, fps, progress)
        put4(16, bass, mid, treb, 0.0_f32)
        put4(32, bass_att, mid_att, treb_att, 0.0_f32)
        ax = aspect_x.abs > 1e-6_f32 ? aspect_x : 1.0_f32
        ay = aspect_y.abs > 1e-6_f32 ? aspect_y : 1.0_f32
        put4(48, ax, ay, 1.0_f32 / ax, 1.0_f32 / ay)
        wf = width > 1.0_f32 ? width : 1.0_f32
        hf = height > 1.0_f32 ? height : 1.0_f32
        put4(64, wf, hf, 1.0_f32 / wf, 1.0_f32 / hf)
        put4(80, roam_cos[0], roam_cos[1], roam_cos[2], roam_cos[3])
        put4(96, roam_sin[0], roam_sin[1], roam_sin[2], roam_sin[3])
        put4(112, slow_roam_cos[0], slow_roam_cos[1], slow_roam_cos[2], slow_roam_cos[3])
        put4(128, slow_roam_sin[0], slow_roam_sin[1], slow_roam_sin[2], slow_roam_sin[3])
        put4(144, hue_shader[0], hue_shader[1], hue_shader[2], hue_shader[3])
        put4(160, rand_frame[0], rand_frame[1], rand_frame[2], rand_frame[3])
        put4(176, rand_preset[0], rand_preset[1], rand_preset[2], rand_preset[3])
        8.times do |g|
          base = g * 4
          put4(
            192 + g * 16,
            base < q.size ? q[base] : 0.0_f32,
            base + 1 < q.size ? q[base + 1] : 0.0_f32,
            base + 2 < q.size ? q[base + 2] : 0.0_f32,
            base + 3 < q.size ? q[base + 3] : 0.0_f32,
          )
        end
        put4(320, tex_wrap ? 1.0_f32 : 0.0_f32, decay, 0.0_f32, is_warp ? 1.0_f32 : 0.0_f32)
        Garnet::Graphics::ShaderParameters.new(self)
      end

      def bytes : Bytes
        @bytes
      end

      @[AlwaysInline]
      private def put4(offset : Int32, x : Float32, y : Float32, z : Float32, w : Float32) : Nil
        IO::ByteFormat::LittleEndian.encode(x.finite? ? x : 0.0_f32, @bytes[offset, 4])
        IO::ByteFormat::LittleEndian.encode(y.finite? ? y : 0.0_f32, @bytes[offset + 4, 4])
        IO::ByteFormat::LittleEndian.encode(z.finite? ? z : 0.0_f32, @bytes[offset + 8, 4])
        IO::ByteFormat::LittleEndian.encode(w.finite? ? w : 0.0_f32, @bytes[offset + 12, 4])
      end
    end

    # Fast 9-tap Gaussian downsample `Fragment2D` used to build the GPU blur pyramid
    # (`blur1`, `blur2`, `blur3`) in 3 tiny downsampled passes.
    @@blur_downsample_fragment : Garnet::Graphics::Fragment2D? = nil

    def self.blur_downsample_fragment : Garnet::Graphics::Fragment2D
      @@blur_downsample_fragment ||= Garnet::Graphics::Fragment2D.custom(
        "milkdrop_blur_downsample",
        glsl: BLUR_DOWNSAMPLE_GLSL,
        metal: BLUR_DOWNSAMPLE_MSL,
        metal_function: "milkdrop_blur_downsample",
        parameter_size: 16,
        parameter_fields: [Garnet::Graphics::ShaderField.new("u_texel", "float4", 0)],
      )
    end

    BLUR_DOWNSAMPLE_GLSL = <<-GLSL
      #version 330 core
      layout(std140) uniform garnet_block2 {
        layout(row_major) mat4 transform;
        vec4 region;
        vec4 tint;
        vec4 flags;
        vec4 sources;
        vec4 target;
      } draw;
      layout(std140) uniform garnet_block4 {
        vec4 u_texel;
      };
      uniform sampler2D garnet_sampler0;
      in vec2 garnet_varying0;
      layout(location = 0) out vec4 frag_color;

      vec2 flip_uv(vec2 p) {
        p = clamp(p, vec2(0.0), vec2(1.0));
        return draw.sources.x != 0.0 ? vec2(p.x, 1.0 - p.y) : p;
      }

      void main() {
        vec2 uv = garnet_varying0;
        vec2 d = u_texel.xy;
        vec4 c = texture(garnet_sampler0, flip_uv(uv)) * 0.25;
        c += texture(garnet_sampler0, flip_uv(uv + vec2(-d.x, 0.0))) * 0.125;
        c += texture(garnet_sampler0, flip_uv(uv + vec2( d.x, 0.0))) * 0.125;
        c += texture(garnet_sampler0, flip_uv(uv + vec2(0.0, -d.y))) * 0.125;
        c += texture(garnet_sampler0, flip_uv(uv + vec2(0.0,  d.y))) * 0.125;
        c += texture(garnet_sampler0, flip_uv(uv + vec2(-d.x, -d.y))) * 0.0625;
        c += texture(garnet_sampler0, flip_uv(uv + vec2( d.x, -d.y))) * 0.0625;
        c += texture(garnet_sampler0, flip_uv(uv + vec2(-d.x,  d.y))) * 0.0625;
        c += texture(garnet_sampler0, flip_uv(uv + vec2( d.x,  d.y))) * 0.0625;
        frag_color = vec4(c.rgb, 1.0);
      }
      GLSL

    BLUR_DOWNSAMPLE_MSL = <<-MSL
      #include <metal_stdlib>
      using namespace metal;

      struct Draw2D_std140 {
        float4x4 transform;
        float4 region;
        float4 tint;
        float4 flags;
        float4 sources;
        float4 target;
      };

      struct BlurDownParams {
        float4 u_texel;
      };

      struct BlurDownIn {
        float2 uv [[user(locn0)]];
      };

      static inline float2 flip_uv(float2 p, constant Draw2D_std140& draw) {
        p = clamp(p, float2(0.0), float2(1.0));
        return draw.sources.x != 0.0 ? float2(p.x, 1.0 - p.y) : p;
      }

      fragment float4 milkdrop_blur_downsample(
        BlurDownIn in [[stage_in]],
        constant Draw2D_std140& draw [[buffer(2)]],
        constant BlurDownParams& params [[buffer(4)]],
        texture2d<float> img [[texture(0)]],
        sampler samp [[sampler(0)]]
      ) {
        float2 uv = in.uv;
        float2 d = params.u_texel.xy;
        float4 c = img.sample(samp, flip_uv(uv, draw)) * 0.25;
        c += img.sample(samp, flip_uv(uv + float2(-d.x, 0.0), draw)) * 0.125;
        c += img.sample(samp, flip_uv(uv + float2( d.x, 0.0), draw)) * 0.125;
        c += img.sample(samp, flip_uv(uv + float2(0.0, -d.y), draw)) * 0.125;
        c += img.sample(samp, flip_uv(uv + float2(0.0,  d.y), draw)) * 0.125;
        c += img.sample(samp, flip_uv(uv + float2(-d.x, -d.y), draw)) * 0.0625;
        c += img.sample(samp, flip_uv(uv + float2( d.x, -d.y), draw)) * 0.0625;
        c += img.sample(samp, flip_uv(uv + float2(-d.x,  d.y), draw)) * 0.0625;
        c += img.sample(samp, flip_uv(uv + float2( d.x,  d.y), draw)) * 0.0625;
        return float4(c.rgb, 1.0);
      }
      MSL

    # Compiles a MilkDrop HLSL `warp_` or `comp_` shader into a `Compiled` GPU
    # shader (GLSL + MSL + `Fragment2D`). Returns `nil` if *source* is blank or
    # cannot be transpiled cleanly (so callers can fall back gracefully).
    @@compile_mutex = Mutex.new
    @@compile_cache = Hash(Tuple(Bool, String), Compiled?).new

    def self.compile(source : String, *, is_warp : Bool, name : String = "") : Compiled?
      return nil if source.blank?
      key = {is_warp, source}
      @@compile_mutex.synchronize do
        return @@compile_cache[key] if @@compile_cache.has_key?(key)
      end
      compiled = begin
        transpiler = Transpiler.new(source, is_warp: is_warp, name: name.empty? ? (is_warp ? "milkdrop_warp" : "milkdrop_comp") : name)
        transpiler.compile
      rescue
        nil
      end
      @@compile_mutex.synchronize do
        @@compile_cache[key] = compiled
      end
      compiled
    end

    # Value types tracked by the HLSL -> GLSL/MSL transpiler for strict type coercion.
    private enum ValType
      Float
      Vec2
      Vec3
      Vec4
      Mat2
      Mat3
      Bool

      def dim : Int32
        case self
        when Float, Bool then 1
        when Vec2        then 2
        when Vec3        then 3
        when Vec4        then 4
        when Mat2        then 4
        when Mat3        then 9
        else                  1
        end
      end

      def vec? : ::Bool
        self == Vec2 || self == Vec3 || self == Vec4
      end

      def scalar? : ::Bool
        self == Float || self == Bool
      end

      def mat? : ::Bool
        self == Mat2 || self == Mat3
      end

      def self.for_dim(d : Int32) : ValType
        case d
        when 2 then Vec2
        when 3 then Vec3
        when 4 then Vec4
        else        Float
        end
      end
    end

    private enum Lang
      GLSL
      MSL
    end

    private enum TokKind
      Ident
      Num
      LParen
      RParen
      LBrace
      RBrace
      LBracket
      RBracket
      Comma
      Semi
      Dot
      Question
      Colon
      Plus
      Minus
      Star
      Slash
      Percent
      Bang
      Assign
      PlusEq
      MinusEq
      StarEq
      SlashEq
      PlusPlus
      MinusMinus
      Eq
      Ne
      Lt
      Le
      Gt
      Ge
      And
      Or
      Eof
    end

    private record Token, kind : TokKind, text : String

    # AST nodes for typed HLSL -> GLSL/MSL emission.
    private abstract class GExpr
    end

    private abstract class GStmt
    end

    private class GLit < GExpr
      getter text : String
      getter type : ValType

      def initialize(@text : String, @type : ValType = ValType::Float)
      end
    end

    private class GVar < GExpr
      getter name : String

      def initialize(@name : String)
      end
    end

    private class GSwizzle < GExpr
      getter target : GExpr
      getter swiz : String

      def initialize(@target : GExpr, @swiz : String)
      end
    end

    private class GIndex < GExpr
      getter target : GExpr
      getter index : GExpr

      def initialize(@target : GExpr, @index : GExpr)
      end
    end

    private class GUnary < GExpr
      getter op : Symbol
      getter operand : GExpr

      def initialize(@op : Symbol, @operand : GExpr)
      end
    end

    private class GBin < GExpr
      getter op : Symbol
      getter lhs : GExpr
      getter rhs : GExpr

      def initialize(@op : Symbol, @lhs : GExpr, @rhs : GExpr)
      end
    end

    private class GTernary < GExpr
      getter cond : GExpr
      getter then_e : GExpr
      getter else_e : GExpr

      def initialize(@cond : GExpr, @then_e : GExpr, @else_e : GExpr)
      end
    end

    private class GAssign < GExpr
      getter name : String
      getter swiz : String?
      getter op : Symbol
      getter rhs : GExpr

      def initialize(@name : String, @swiz : String?, @op : Symbol, @rhs : GExpr)
      end
    end

    private class GCtor < GExpr
      getter type : ValType
      getter args : Array(GExpr)

      def initialize(@type : ValType, @args : Array(GExpr))
      end
    end

    private class GCall < GExpr
      getter name : String
      getter args : Array(GExpr)
      getter sampler_hint : Symbol

      def initialize(@name : String, @args : Array(GExpr), @sampler_hint : Symbol = :main)
      end
    end

    private class GDeclStmt < GStmt
      getter type : ValType
      getter vars : Array(Tuple(String, GExpr?))

      def initialize(@type : ValType, @vars : Array(Tuple(String, GExpr?)))
      end
    end

    private class GExprStmt < GStmt
      getter expr : GExpr

      def initialize(@expr : GExpr)
      end
    end

    private class GReturnStmt < GStmt
      getter expr : GExpr?

      def initialize(@expr : GExpr?)
      end
    end

    private class GBlockStmt < GStmt
      getter stmts : Array(GStmt)

      def initialize(@stmts : Array(GStmt))
      end
    end

    private class GIfStmt < GStmt
      getter cond : GExpr
      getter then_s : GStmt
      getter else_s : GStmt?

      def initialize(@cond : GExpr, @then_s : GStmt, @else_s : GStmt?)
      end
    end

    private class GForStmt < GStmt
      getter init : GStmt?
      getter cond : GExpr?
      getter step : GExpr?
      getter body : GStmt

      def initialize(@init : GStmt?, @cond : GExpr?, @step : GExpr?, @body : GStmt)
      end
    end

    private record GHelperFunc, ret_type : ValType, name : String, params : Array(Tuple(ValType, String)), body : GStmt

    # HLSL -> GLSL 330 + MSL transpiler.
    private class Transpiler
      @tokens : Array(Token)
      @pos : Int32 = 0
      @is_warp : Bool
      @name : String
      @helpers = [] of GHelperFunc
      @helper_types = {} of String => ValType
      @global_decls = [] of GDeclStmt
      @uses_blur1 : Bool = false
      @uses_blur2 : Bool = false
      @uses_blur3 : Bool = false
      @uses_noise : Bool = false

      TYPES = {
        "float"    => ValType::Float,
        "float1"   => ValType::Float,
        "half"     => ValType::Float,
        "half1"    => ValType::Float,
        "int"      => ValType::Float,
        "int1"     => ValType::Float,
        "uint"     => ValType::Float,
        "float2"   => ValType::Vec2,
        "half2"    => ValType::Vec2,
        "int2"     => ValType::Vec2,
        "uint2"    => ValType::Vec2,
        "float3"   => ValType::Vec3,
        "half3"    => ValType::Vec3,
        "int3"     => ValType::Vec3,
        "uint3"    => ValType::Vec3,
        "float4"   => ValType::Vec4,
        "half4"    => ValType::Vec4,
        "int4"     => ValType::Vec4,
        "uint4"    => ValType::Vec4,
        "float2x2" => ValType::Mat2,
        "float3x3" => ValType::Mat3,
        "bool"     => ValType::Bool,
      }

      # Built-in MilkDrop uniform/varying types
      BUILTINS = {
        "uv"                  => ValType::Vec2,
        "uv_orig"             => ValType::Vec2,
        "rad"                 => ValType::Float,
        "ang"                 => ValType::Float,
        "ret"                 => ValType::Vec3,
        "time"                => ValType::Float,
        "frame"               => ValType::Float,
        "fps"                 => ValType::Float,
        "progress"            => ValType::Float,
        "bass"                => ValType::Float,
        "mid"                 => ValType::Float,
        "treb"                => ValType::Float,
        "bass_att"            => ValType::Float,
        "mid_att"             => ValType::Float,
        "treb_att"            => ValType::Float,
        "aspect"              => ValType::Vec4,
        "texsize"             => ValType::Vec4,
        "texsize_noise_lq"    => ValType::Vec4,
        "texsize_noise_mq"    => ValType::Vec4,
        "texsize_noise_hq"    => ValType::Vec4,
        "texsize_noisevol_lq" => ValType::Vec4,
        "texsize_noisevol_hq" => ValType::Vec4,
        "roam_cos"            => ValType::Vec4,
        "roam_sin"            => ValType::Vec4,
        "slow_roam_cos"       => ValType::Vec4,
        "slow_roam_sin"       => ValType::Vec4,
        "hue_shader"          => ValType::Vec4,
        "rand_frame"          => ValType::Vec4,
        "rand_preset"         => ValType::Vec4,
        "blur1_min"           => ValType::Float,
        "blur1_max"           => ValType::Float,
        "blur2_min"           => ValType::Float,
        "blur2_max"           => ValType::Float,
        "blur3_min"           => ValType::Float,
        "blur3_max"           => ValType::Float,
        "M_PI"                => ValType::Float,
        "M_PI_2"              => ValType::Float,
        "M_INV_PI_2"          => ValType::Float,
        "pi"                  => ValType::Float,
        "PI"                  => ValType::Float,
      }

      # Reserved keywords in GLSL 330 or MSL that MilkDrop presets sometimes use as variable names.
      RESERVED = Set{
        "sample", "input", "output", "in", "out", "inout", "texture", "sampler",
        "filter", "half", "fixed", "point", "line", "smooth", "flat", "centroid",
        "patch", "active", "common", "partition", "resource", "superp", "varying",
        "attribute", "uniform", "buffer", "device", "constant", "thread", "kernel",
        "vertex", "fragment", "draw", "u", "tex_main", "samp_main", "tex_blur",
        "samp_blur", "tex_noise", "samp_noise", "frag_color", "main",
        "mod", "fmod", "mix", "fract", "clamp", "step", "smoothstep", "sign",
        "length", "dot", "cross", "min", "max", "abs", "sin", "cos", "tan",
        "pow", "exp", "exp2", "log", "log2", "log10", "sqrt", "rsqrt", "floor",
        "ceil", "round", "atan", "atan2", "saturate", "reflect", "normalize",
        "distance", "inversesqrt", "dFdx", "dFdy", "dfdx", "dfdy",
      }

      def initialize(source : String, *, @is_warp : Bool, @name : String)
        @tokens = tokenize(Shader.preprocess(source))
      end

      def compile : Compiled?
        body_stmts = parse_program
        return nil if body_stmts.empty?

        glsl = emit_glsl(body_stmts)
        metal = emit_msl(body_stmts)
        Compiled.new(@name, glsl, metal, @uses_blur1, @uses_blur2, @uses_blur3, @uses_noise, @is_warp)
      end

      # --- Parser ---

      private def parse_program : Array(GStmt)
        stmts = [] of GStmt
        if idx = @tokens.index { |t| t.kind == TokKind::Ident && t.text == "shader_body" }
          while @pos < idx
            before = @pos
            if peek.kind == TokKind::Ident && peek.text.in?({"sampler", "sampler2D", "sampler3D"})
              @pos += 1
              while @pos < idx && peek.kind != TokKind::Semi
                @pos += 1
              end
              match(TokKind::Semi)
            elsif peek.kind == TokKind::Ident && peek.text.in?({"static", "const"})
              @pos += 1
            elsif peek.kind == TokKind::Ident && TYPES.has_key?(peek.text) &&
                  peek(1).kind == TokKind::Ident && peek(2).kind == TokKind::LParen
              parse_helper_func
            elsif peek.kind == TokKind::Ident && TYPES.has_key?(peek.text)
              if s = parse_decl_stmt
                @global_decls << s
              end
            else
              @pos += 1
            end
            @pos += 1 if @pos == before
          end

          @pos = idx + 1
          if peek.kind == TokKind::LBrace
            @pos += 1
            while peek.kind != TokKind::RBrace && peek.kind != TokKind::Eof
              before = @pos
              if s = parse_stmt
                stmts << s
              end
              @pos += 1 if @pos == before
            end
            return stmts
          end
        end

        while peek.kind != TokKind::Eof
          before = @pos
          if s = parse_stmt
            stmts << s
          end
          @pos += 1 if @pos == before
        end
        stmts
      end

      private def parse_helper_func : Nil
        ret_type = TYPES[advance.text]? || ValType::Float
        name = advance.text
        match(TokKind::LParen)
        params = [] of Tuple(ValType, String)
        while peek.kind != TokKind::RParen && peek.kind != TokKind::Eof
          while peek.kind == TokKind::Ident && peek.text.in?({"in", "out", "inout", "const"})
            @pos += 1
          end
          ptype = if peek.kind == TokKind::Ident && TYPES.has_key?(peek.text)
                    TYPES[advance.text]
                  else
                    ValType::Float
                  end
          if peek.kind == TokKind::Ident
            params << {ptype, advance.text}
          end
          break unless match(TokKind::Comma)
        end
        match(TokKind::RParen)
        if peek.kind == TokKind::LBrace
          @helper_types[name] = ret_type
          body = parse_stmt || GBlockStmt.new([] of GStmt)
          @helpers << GHelperFunc.new(ret_type, name, params, body)
        end
      end

      private def peek(offset : Int32 = 0) : Token
        i = @pos + offset
        i < @tokens.size ? @tokens[i] : Token.new(TokKind::Eof, "")
      end

      private def advance : Token
        t = peek
        @pos += 1 if @pos < @tokens.size
        t
      end

      private def match(kind : TokKind) : Bool
        if peek.kind == kind
          @pos += 1
          true
        else
          false
        end
      end

      private def parse_stmt : GStmt?
        case peek.kind
        when TokKind::Semi, TokKind::Comma
          @pos += 1
          return nil
        when TokKind::LBrace
          @pos += 1
          list = [] of GStmt
          while peek.kind != TokKind::RBrace && peek.kind != TokKind::Eof
            before = @pos
            if s = parse_stmt
              list << s
            end
            @pos += 1 if @pos == before
          end
          match(TokKind::RBrace)
          return GBlockStmt.new(list)
        when TokKind::Ident
          case peek.text
          when "if"
            @pos += 1
            match(TokKind::LParen)
            cond = parse_expr
            match(TokKind::RParen)
            then_s = parse_stmt || GBlockStmt.new([] of GStmt)
            else_s = nil.as(GStmt?)
            if peek.kind == TokKind::Ident && peek.text == "else"
              @pos += 1
              else_s = parse_stmt
            end
            return GIfStmt.new(cond, then_s, else_s)
          when "for"
            @pos += 1
            match(TokKind::LParen)
            init = peek.kind == TokKind::Semi ? nil : parse_stmt
            match(TokKind::Semi) if init.nil?
            cond = peek.kind == TokKind::Semi ? nil : parse_expr
            match(TokKind::Semi)
            step = peek.kind == TokKind::RParen ? nil : parse_expr
            match(TokKind::RParen)
            body = parse_stmt || GBlockStmt.new([] of GStmt)
            return GForStmt.new(init, cond, step, body)
          when "return"
            @pos += 1
            if peek.kind == TokKind::Semi
              @pos += 1
              return GReturnStmt.new(nil)
            end
            expr = parse_expr
            match(TokKind::Semi)
            return GReturnStmt.new(expr)
          when "const", "static"
            @pos += 1
            return parse_stmt
          when .in?(TYPES.keys)
            return parse_decl_stmt
          end
        end

        expr = parse_expr
        match(TokKind::Semi) || match(TokKind::Comma)
        GExprStmt.new(expr)
      end

      private def parse_decl_stmt : GDeclStmt?
        type_name = advance.text
        vtype = TYPES[type_name]? || ValType::Float
        vars = [] of Tuple(String, GExpr?)
        loop do
          break unless peek.kind == TokKind::Ident
          name = advance.text
          init = match(TokKind::Assign) ? parse_expr : nil
          vars << {name, init}
          break unless match(TokKind::Comma)
        end
        match(TokKind::Semi)
        vars.empty? ? nil : GDeclStmt.new(vtype, vars)
      end

      private def parse_expr : GExpr
        parse_assign
      end

      private def parse_assign : GExpr
        if peek.kind == TokKind::Ident
          save = @pos
          name = advance.text
          swiz = nil.as(String?)
          if match(TokKind::Dot) && peek.kind == TokKind::Ident
            candidate = advance.text
            if valid_swizzle?(candidate)
              swiz = candidate
            end
          end
          op = case peek.kind
               when TokKind::Assign  then :set
               when TokKind::PlusEq  then :add
               when TokKind::MinusEq then :sub
               when TokKind::StarEq  then :mul
               when TokKind::SlashEq then :div
               else                       nil
               end
          if op
            @pos += 1
            rhs = parse_assign
            return GAssign.new(name, swiz, op, rhs)
          end
          @pos = save
        end
        parse_ternary
      end

      private def parse_ternary : GExpr
        expr = parse_or
        if match(TokKind::Question)
          then_e = parse_expr
          match(TokKind::Colon)
          else_e = parse_ternary
          return GTernary.new(expr, then_e, else_e)
        end
        expr
      end

      private def parse_or : GExpr
        expr = parse_and
        while match(TokKind::Or)
          expr = GBin.new(:or, expr, parse_and)
        end
        expr
      end

      private def parse_and : GExpr
        expr = parse_equality
        while match(TokKind::And)
          expr = GBin.new(:and, expr, parse_equality)
        end
        expr
      end

      private def parse_equality : GExpr
        expr = parse_comparison
        loop do
          if match(TokKind::Eq)
            expr = GBin.new(:eq, expr, parse_comparison)
          elsif match(TokKind::Ne)
            expr = GBin.new(:ne, expr, parse_comparison)
          else
            break
          end
        end
        expr
      end

      private def parse_comparison : GExpr
        expr = parse_term
        loop do
          if match(TokKind::Lt)
            expr = GBin.new(:lt, expr, parse_term)
          elsif match(TokKind::Le)
            expr = GBin.new(:le, expr, parse_term)
          elsif match(TokKind::Gt)
            expr = GBin.new(:gt, expr, parse_term)
          elsif match(TokKind::Ge)
            expr = GBin.new(:ge, expr, parse_term)
          else
            break
          end
        end
        expr
      end

      private def parse_term : GExpr
        expr = parse_factor
        loop do
          if match(TokKind::Plus)
            expr = GBin.new(:add, expr, parse_factor)
          elsif match(TokKind::Minus)
            expr = GBin.new(:sub, expr, parse_factor)
          else
            break
          end
        end
        expr
      end

      private def parse_factor : GExpr
        expr = parse_unary
        loop do
          if match(TokKind::Star)
            expr = GBin.new(:mul, expr, parse_unary)
          elsif match(TokKind::Slash)
            expr = GBin.new(:div, expr, parse_unary)
          elsif match(TokKind::Percent)
            expr = GBin.new(:mod, expr, parse_unary)
          else
            break
          end
        end
        expr
      end

      private def parse_unary : GExpr
        if match(TokKind::Minus)
          GUnary.new(:neg, parse_unary)
        elsif match(TokKind::Plus)
          parse_unary
        elsif match(TokKind::Bang)
          GUnary.new(:not, parse_unary)
        elsif match(TokKind::PlusPlus) && peek.kind == TokKind::Ident
          name = advance.text
          GAssign.new(name, nil, :add, GLit.new("1.0"))
        elsif match(TokKind::MinusMinus) && peek.kind == TokKind::Ident
          name = advance.text
          GAssign.new(name, nil, :sub, GLit.new("1.0"))
        else
          parse_postfix
        end
      end

      private def parse_postfix : GExpr
        expr = parse_primary
        loop do
          if match(TokKind::Dot)
            if peek.kind == TokKind::Ident
              swiz = advance.text
              if valid_swizzle?(swiz)
                expr = GSwizzle.new(expr, swiz)
              end
            end
          elsif match(TokKind::LBracket)
            idx_e = parse_expr
            match(TokKind::RBracket)
            expr = GIndex.new(expr, idx_e)
          elsif match(TokKind::PlusPlus) && expr.is_a?(GVar)
            expr = GAssign.new(expr.name, nil, :add, GLit.new("1.0"))
          elsif match(TokKind::MinusMinus) && expr.is_a?(GVar)
            expr = GAssign.new(expr.name, nil, :sub, GLit.new("1.0"))
          else
            break
          end
        end
        expr
      end

      private def parse_primary : GExpr
        t = peek
        case t.kind
        when TokKind::Num
          @pos += 1
          GLit.new(format_float_lit(t.text))
        when TokKind::LParen
          @pos += 1
          if peek.kind == TokKind::Ident && TYPES.has_key?(peek.text) && peek(1).kind == TokKind::RParen
            vtype = TYPES[advance.text]
            @pos += 1
            inner = parse_unary
            return GCtor.new(vtype, [inner])
          end
          expr = parse_expr
          match(TokKind::RParen)
          expr
        when TokKind::Ident
          @pos += 1
          name = t.text
          if match(TokKind::LParen)
            sampler_hint = :main
            args = [] of GExpr
            if peek.kind != TokKind::RParen
              loop do
                if (name == "tex2D" || name == "tex2d" || name == "tex3D" || name == "tex3d") && args.empty? && peek.kind == TokKind::Ident
                  sname = peek.text
                  if sname.includes?("blur1")
                    sampler_hint = :blur1
                    @uses_blur1 = true
                  elsif sname.includes?("blur2")
                    sampler_hint = :blur2
                    @uses_blur2 = true
                  elsif sname.includes?("blur3")
                    sampler_hint = :blur3
                    @uses_blur3 = true
                  elsif sname.includes?("noise")
                    sampler_hint = :noise
                    @uses_noise = true
                  elsif sname.includes?("pw_main")
                    sampler_hint = :pw_main
                  elsif sname.includes?("fc_main") || sname.includes?("pc_main")
                    sampler_hint = :fc_main
                  end
                end
                args << parse_expr
                break unless match(TokKind::Comma)
              end
            end
            match(TokKind::RParen)

            @uses_blur1 = true if name == "GetBlur1" || name == "getblur1"
            @uses_blur2 = true if name == "GetBlur2" || name == "getblur2"
            @uses_blur3 = true if name == "GetBlur3" || name == "getblur3"
            @uses_noise = true if name == "tex3D" || name == "tex3d"

            if vtype = TYPES[name]?
              return GCtor.new(vtype, args)
            else
              return GCall.new(name, args, sampler_hint)
            end
          else
            case name
            when "true"  then GLit.new("true", ValType::Bool)
            when "false" then GLit.new("false", ValType::Bool)
            else              GVar.new(name)
            end
          end
        else
          GLit.new("0.0")
        end
      end

      private def valid_swizzle?(s : String) : Bool
        return false if s.empty? || s.size > 4
        s.each_char.all? { |c| c.in?({'x', 'y', 'z', 'w', 'r', 'g', 'b', 'a'}) }
      end

      private def format_float_lit(raw : String) : String
        s = raw.rstrip("fFhHuU")
        s = "0" + s if s.starts_with?('.')
        s = s + "0" if s.ends_with?('.')
        unless s.includes?('.') || s.includes?('e') || s.includes?('E')
          s = s + ".0"
        end
        s
      end

      private def tokenize(src : String) : Array(Token)
        tokens = [] of Token
        i = 0
        n = src.size
        while i < n
          c = src[i]
          if c.whitespace?
            i += 1
            next
          end
          if c.ascii_number? || (c == '.' && i + 1 < n && src[i + 1].ascii_number?)
            start = i
            has_dot = c == '.'
            i += 1
            while i < n
              ch = src[i]
              if ch.ascii_number?
                i += 1
              elsif ch == '.' && !has_dot
                has_dot = true
                i += 1
              elsif ch == 'e' || ch == 'E'
                i += 1
                i += 1 if i < n && (src[i] == '+' || src[i] == '-')
              elsif ch == 'f' || ch == 'F' || ch == 'h' || ch == 'H' || ch == 'u' || ch == 'U'
                i += 1
                break
              else
                break
              end
            end
            tokens << Token.new(TokKind::Num, src[start...i])
            next
          end
          if c.ascii_letter? || c == '_'
            start = i
            i += 1
            while i < n && (src[i].ascii_alphanumeric? || src[i] == '_')
              i += 1
            end
            tokens << Token.new(TokKind::Ident, src[start...i])
            next
          end
          if i + 1 < n
            two = src[i, 2]
            tok = case two
                  when "+=" then TokKind::PlusEq
                  when "-=" then TokKind::MinusEq
                  when "*=" then TokKind::StarEq
                  when "/=" then TokKind::SlashEq
                  when "++" then TokKind::PlusPlus
                  when "--" then TokKind::MinusMinus
                  when "==" then TokKind::Eq
                  when "!=" then TokKind::Ne
                  when "<=" then TokKind::Le
                  when ">=" then TokKind::Ge
                  when "&&" then TokKind::And
                  when "||" then TokKind::Or
                  else           nil
                  end
            if tok
              tokens << Token.new(tok, two)
              i += 2
              next
            end
          end
          tok = case c
                when '(' then TokKind::LParen
                when ')' then TokKind::RParen
                when '{' then TokKind::LBrace
                when '}' then TokKind::RBrace
                when '[' then TokKind::LBracket
                when ']' then TokKind::RBracket
                when ',' then TokKind::Comma
                when ';' then TokKind::Semi
                when '.' then TokKind::Dot
                when '?' then TokKind::Question
                when ':' then TokKind::Colon
                when '+' then TokKind::Plus
                when '-' then TokKind::Minus
                when '*' then TokKind::Star
                when '/' then TokKind::Slash
                when '%' then TokKind::Percent
                when '!' then TokKind::Bang
                when '=' then TokKind::Assign
                when '<' then TokKind::Lt
                when '>' then TokKind::Gt
                else          nil
                end
          tokens << Token.new(tok, c.to_s) if tok
          i += 1
        end
        tokens << Token.new(TokKind::Eof, "")
        tokens
      end

      # --- Code Emission (GLSL 330 core + MSL) ---

      private def readonly_builtin?(name : String) : ::Bool
        return false if name.in?({"uv", "uv_orig", "rad", "ang", "ret"})
        return true if BUILTINS.has_key?(name)
        name.starts_with?('q') && name.size <= 3 && (1..32).includes?(name[1..].to_i? || 0)
      end

      private def base_scope : Hash(String, ValType)
        scope = BUILTINS.dup
        32.times { |i| scope["q#{i + 1}"] = ValType::Float }
        scope
      end

      private def safe_ident(name : String) : String
        return name if BUILTINS.has_key?(name) || (name.starts_with?('q') && name.size <= 3 && (1..32).includes?(name[1..].to_i? || 0))
        RESERVED.includes?(name) ? "md_v_#{name}" : name
      end

      private def type_str(t : ValType, lang : Lang) : String
        case lang
        in .glsl?
          case t
          in .float? then "float"
          in .vec2?  then "vec2"
          in .vec3?  then "vec3"
          in .vec4?  then "vec4"
          in .mat2?  then "mat2"
          in .mat3?  then "mat3"
          in .bool?  then "bool"
          end
        in .msl?
          case t
          in .float? then "float"
          in .vec2?  then "float2"
          in .vec3?  then "float3"
          in .vec4?  then "float4"
          in .mat2?  then "float2x2"
          in .mat3?  then "float3x3"
          in .bool?  then "bool"
          end
        end
      end

      private def zero_lit(t : ValType, lang : Lang) : String
        case t
        in .float? then "0.0"
        in .bool?  then "false"
        in .vec2?, .vec3?, .vec4?, .mat2?, .mat3?
          "#{type_str(t, lang)}(0.0)"
        end
      end

      private def coerce(code : String, from : ValType, to : ValType, lang : Lang) : String
        return code if from == to

        if to == ValType::Bool
          return from == ValType::Float ? "((#{code}) != 0.0)" : "((#{code}).x != 0.0)"
        end
        if from == ValType::Bool
          f = "((#{code}) ? 1.0 : 0.0)"
          return to == ValType::Float ? f : "#{type_str(to, lang)}(#{f})"
        end

        case {from, to}
        when {ValType::Float, ValType::Vec2},
             {ValType::Float, ValType::Vec3},
             {ValType::Float, ValType::Vec4},
             {ValType::Float, ValType::Mat2},
             {ValType::Float, ValType::Mat3}
          "#{type_str(to, lang)}(#{code})"
        when {ValType::Vec4, ValType::Vec3}  then "(#{code}).xyz"
        when {ValType::Vec4, ValType::Vec2}  then "(#{code}).xy"
        when {ValType::Vec4, ValType::Float} then "(#{code}).x"
        when {ValType::Vec3, ValType::Vec2}  then "(#{code}).xy"
        when {ValType::Vec3, ValType::Float} then "(#{code}).x"
        when {ValType::Vec3, ValType::Vec4}  then "#{type_str(ValType::Vec4, lang)}(#{code}, 1.0)"
        when {ValType::Vec2, ValType::Float} then "(#{code}).x"
        when {ValType::Vec2, ValType::Vec3}  then "#{type_str(ValType::Vec3, lang)}(#{code}, 0.0)"
        when {ValType::Vec2, ValType::Vec4}  then "#{type_str(ValType::Vec4, lang)}(#{code}, 0.0, 1.0)"
        else
          code
        end
      end

      private def unify_vec(a : ValType, b : ValType) : ValType
        return a if a == b
        return b if a.scalar? && b.vec?
        return a if b.scalar? && a.vec?
        if a.vec? && b.vec?
          return ValType.for_dim(Math.min(a.dim, b.dim))
        end
        ValType::Float
      end

      private def emit_glsl(body_stmts : Array(GStmt)) : String
        io = String::Builder.new(4096)
        io << <<-GLSL
        #version 330 core
        layout(std140) uniform garnet_block2 {
          layout(row_major) mat4 transform;
          vec4 region;
          vec4 tint;
          vec4 flags;
          vec4 sources;
          vec4 target;
        } draw;
        layout(std140) uniform garnet_block4 {
          vec4 u_time_frame_fps_prog;
          vec4 u_audio;
          vec4 u_audio_att;
          vec4 u_aspect;
          vec4 u_texsize;
          vec4 u_roam_cos;
          vec4 u_roam_sin;
          vec4 u_slow_roam_cos;
          vec4 u_slow_roam_sin;
          vec4 u_hue_shader;
          vec4 u_rand_frame;
          vec4 u_rand_preset;
          vec4 u_q1_4;
          vec4 u_q5_8;
          vec4 u_q9_12;
          vec4 u_q13_16;
          vec4 u_q17_20;
          vec4 u_q21_24;
          vec4 u_q25_28;
          vec4 u_q29_32;
          vec4 u_flags;
        };
        uniform sampler2D garnet_sampler0;
        uniform sampler2D garnet_sampler1;
        uniform sampler2D garnet_sampler5;
        in vec2 garnet_varying0;
        in vec2 garnet_varying2;
        layout(location = 0) out vec4 frag_color;

        const float M_PI = 3.14159265358979;
        const float M_PI_2 = 1.57079632679490;
        const float M_INV_PI_2 = 0.63661977236758;
        const float pi = 3.14159265358979;
        const float PI = 3.14159265358979;
        const vec4 texsize_noise_lq = vec4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        const vec4 texsize_noise_mq = vec4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        const vec4 texsize_noise_hq = vec4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        const vec4 texsize_noisevol_lq = vec4(32.0, 32.0, 1.0/32.0, 1.0/32.0);
        const vec4 texsize_noisevol_hq = vec4(32.0, 32.0, 1.0/32.0, 1.0/32.0);
        const float blur1_min = 0.0;
        const float blur1_max = 1.0;
        const float blur2_min = 0.0;
        const float blur2_max = 1.0;
        const float blur3_min = 0.0;
        const float blur3_max = 1.0;

        vec2 md_flip(vec2 p) {
          return draw.sources.x != 0.0 ? vec2(p.x, 1.0 - p.y) : p;
        }
        vec4 md_tex_main(vec2 p) {
          vec2 q = u_flags.x > 0.5 ? fract(p) : clamp(p, vec2(0.0), vec2(1.0));
          return texture(garnet_sampler0, md_flip(q));
        }
        vec4 md_tex_pw_main(vec2 p) {
          vec2 q = (floor(fract(p) * u_texsize.xy) + 0.5) * u_texsize.zw;
          return texture(garnet_sampler0, md_flip(q));
        }
        vec4 md_tex_fc_main(vec2 p) {
          return texture(garnet_sampler0, md_flip(clamp(p, vec2(0.0), vec2(1.0))));
        }
        vec3 md_blur1(vec2 p) {
          vec2 q = clamp(p, vec2(0.002), vec2(0.998));
          vec2 a = vec2(q.x * 0.5, q.y);
          return texture(garnet_sampler1, md_flip(a)).rgb;
        }
        vec3 md_blur2(vec2 p) {
          vec2 q = clamp(p, vec2(0.004), vec2(0.996));
          vec2 a = vec2(0.5 + q.x * 0.25, q.y * 0.5);
          return texture(garnet_sampler1, md_flip(a)).rgb;
        }
        vec3 md_blur3(vec2 p) {
          vec2 q = clamp(p, vec2(0.008), vec2(0.992));
          vec2 a = vec2(0.5 + q.x * 0.125, 0.5 + q.y * 0.25);
          return texture(garnet_sampler1, md_flip(a)).rgb;
        }
        vec4 md_noise2d(vec2 p) {
          return texture(garnet_sampler5, fract(p));
        }
        vec4 md_noise3d(vec3 p) {
          float zf = p.z * 32.0;
          float z0 = floor(zf);
          float zt = zf - z0;
          float z1 = z0 + 1.0;
          vec4 c0 = texture(garnet_sampler5, fract(p.xy + z0 * vec2(0.1731, 0.3173)));
          vec4 c1 = texture(garnet_sampler5, fract(p.xy + z1 * vec2(0.1731, 0.3173)));
          return mix(c0, c1, zt);
        }
        float md_lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

        #define time u_time_frame_fps_prog.x
        #define frame u_time_frame_fps_prog.y
        #define fps u_time_frame_fps_prog.z
        #define progress u_time_frame_fps_prog.w
        #define bass u_audio.x
        #define mid u_audio.y
        #define treb u_audio.z
        #define bass_att u_audio_att.x
        #define mid_att u_audio_att.y
        #define treb_att u_audio_att.z
        #define aspect u_aspect
        #define texsize u_texsize
        #define roam_cos u_roam_cos
        #define roam_sin u_roam_sin
        #define slow_roam_cos u_slow_roam_cos
        #define slow_roam_sin u_slow_roam_sin
        #define hue_shader u_hue_shader
        #define rand_frame u_rand_frame
        #define rand_preset u_rand_preset
        #define q1 u_q1_4.x
        #define q2 u_q1_4.y
        #define q3 u_q1_4.z
        #define q4 u_q1_4.w
        #define q5 u_q5_8.x
        #define q6 u_q5_8.y
        #define q7 u_q5_8.z
        #define q8 u_q5_8.w
        #define q9 u_q9_12.x
        #define q10 u_q9_12.y
        #define q11 u_q9_12.z
        #define q12 u_q9_12.w
        #define q13 u_q13_16.x
        #define q14 u_q13_16.y
        #define q15 u_q13_16.z
        #define q16 u_q13_16.w
        #define q17 u_q17_20.x
        #define q18 u_q17_20.y
        #define q19 u_q17_20.z
        #define q20 u_q17_20.w
        #define q21 u_q21_24.x
        #define q22 u_q21_24.y
        #define q23 u_q21_24.z
        #define q24 u_q21_24.w
        #define q25 u_q25_28.x
        #define q26 u_q25_28.y
        #define q27 u_q25_28.z
        #define q28 u_q25_28.w
        #define q29 u_q29_32.x
        #define q30 u_q29_32.y
        #define q31 u_q29_32.z
        #define q32 u_q29_32.w

        GLSL

        # Helper functions
        @helpers.each do |h|
          h_scope = base_scope
          params_str = h.params.map do |(pt, pn)|
            h_scope[pn] = pt
            "#{type_str(pt, Lang::GLSL)} #{safe_ident(pn)}"
          end.join(", ")
          io << "#{type_str(h.ret_type, Lang::GLSL)} #{safe_ident(h.name)}(#{params_str}) {\n"
          emit_stmt(io, h.body, h_scope, Lang::GLSL, 1, h.ret_type)
          io << "}\n"
        end

        io << "\nvoid main() {\n"
        if @is_warp
          io << "  vec2 uv = garnet_varying0;\n"
          io << "  vec2 uv_orig = garnet_varying2;\n"
        else
          io << "  vec2 uv = garnet_varying0;\n"
          io << "  vec2 uv_orig = garnet_varying0;\n"
        end
        io << "  vec2 md_d = (uv_orig - vec2(0.5)) * 2.0;\n"
        io << "  float rad = length(md_d);\n"
        io << "  float ang = atan(md_d.y, md_d.x);\n"
        io << "  vec3 ret = vec3(0.0);\n"

        scope = base_scope
        @global_decls.each { |d| emit_stmt(io, d, scope, Lang::GLSL, 1, nil) }
        body_stmts.each { |s| emit_stmt(io, s, scope, Lang::GLSL, 1, nil) }

        io << "  frag_color = vec4(clamp(ret, vec3(0.0), vec3(1.0)), 1.0);\n"
        io << "}\n"
        io.to_s
      end

      private def emit_msl(body_stmts : Array(GStmt)) : String
        io = String::Builder.new(4096)
        io << <<-MSL
        #include <metal_stdlib>
        using namespace metal;

        struct Draw2D_std140 {
          float4x4 transform;
          float4 region;
          float4 tint;
          float4 flags;
          float4 sources;
          float4 target;
        };

        struct MilkdropParams {
          float4 u_time_frame_fps_prog;
          float4 u_audio;
          float4 u_audio_att;
          float4 u_aspect;
          float4 u_texsize;
          float4 u_roam_cos;
          float4 u_roam_sin;
          float4 u_slow_roam_cos;
          float4 u_slow_roam_sin;
          float4 u_hue_shader;
          float4 u_rand_frame;
          float4 u_rand_preset;
          float4 u_q1_4;
          float4 u_q5_8;
          float4 u_q9_12;
          float4 u_q13_16;
          float4 u_q17_20;
          float4 u_q21_24;
          float4 u_q25_28;
          float4 u_q29_32;
          float4 u_flags;
        };

        struct MilkdropIn {
          float2 uv [[user(locn0)]];
          float2 uv_orig [[user(locn2)]];
        };

        #define MD_P constant Draw2D_std140& draw, constant MilkdropParams& u, texture2d<float> tex_main, sampler samp_main, texture2d<float> tex_blur, sampler samp_blur, texture2d<float> tex_noise, sampler samp_noise
        #define MD_A draw, u, tex_main, samp_main, tex_blur, samp_blur, tex_noise, samp_noise

        constant float M_PI = 3.14159265358979;
        constant float M_PI_2 = 1.57079632679490;
        constant float M_INV_PI_2 = 0.63661977236758;
        constant float pi = 3.14159265358979;
        constant float PI = 3.14159265358979;
        constant float4 texsize_noise_lq = float4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        constant float4 texsize_noise_mq = float4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        constant float4 texsize_noise_hq = float4(256.0, 256.0, 1.0/256.0, 1.0/256.0);
        constant float4 texsize_noisevol_lq = float4(32.0, 32.0, 1.0/32.0, 1.0/32.0);
        constant float4 texsize_noisevol_hq = float4(32.0, 32.0, 1.0/32.0, 1.0/32.0);
        constant float blur1_min = 0.0;
        constant float blur1_max = 1.0;
        constant float blur2_min = 0.0;
        constant float blur2_max = 1.0;
        constant float blur3_min = 0.0;
        constant float blur3_max = 1.0;

        static inline float2 md_flip(float2 p, constant Draw2D_std140& draw) {
          return draw.sources.x != 0.0 ? float2(p.x, 1.0 - p.y) : p;
        }
        static inline float4 md_tex_main(MD_P, float2 p) {
          float2 q = u.u_flags.x > 0.5 ? fract(p) : clamp(p, float2(0.0), float2(1.0));
          return tex_main.sample(samp_main, md_flip(q, draw));
        }
        static inline float4 md_tex_pw_main(MD_P, float2 p) {
          float2 q = (floor(fract(p) * u.u_texsize.xy) + 0.5) * u.u_texsize.zw;
          return tex_main.sample(samp_main, md_flip(q, draw));
        }
        static inline float4 md_tex_fc_main(MD_P, float2 p) {
          return tex_main.sample(samp_main, md_flip(clamp(p, float2(0.0), float2(1.0)), draw));
        }
        static inline float3 md_blur1(MD_P, float2 p) {
          float2 q = clamp(p, float2(0.002), float2(0.998));
          float2 a = float2(q.x * 0.5, q.y);
          return tex_blur.sample(samp_blur, md_flip(a, draw)).rgb;
        }
        static inline float3 md_blur2(MD_P, float2 p) {
          float2 q = clamp(p, float2(0.004), float2(0.996));
          float2 a = float2(0.5 + q.x * 0.25, q.y * 0.5);
          return tex_blur.sample(samp_blur, md_flip(a, draw)).rgb;
        }
        static inline float3 md_blur3(MD_P, float2 p) {
          float2 q = clamp(p, float2(0.008), float2(0.992));
          float2 a = float2(0.5 + q.x * 0.125, 0.5 + q.y * 0.25);
          return tex_blur.sample(samp_blur, md_flip(a, draw)).rgb;
        }
        static inline float4 md_noise2d(MD_P, float2 p) {
          return tex_noise.sample(samp_noise, fract(p));
        }
        static inline float4 md_noise3d(MD_P, float3 p) {
          float zf = p.z * 32.0;
          float z0 = floor(zf);
          float zt = zf - z0;
          float z1 = z0 + 1.0;
          float4 c0 = tex_noise.sample(samp_noise, fract(p.xy + z0 * float2(0.1731, 0.3173)));
          float4 c1 = tex_noise.sample(samp_noise, fract(p.xy + z1 * float2(0.1731, 0.3173)));
          return mix(c0, c1, zt);
        }
        static inline float md_lum(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }

        #define time u.u_time_frame_fps_prog.x
        #define frame u.u_time_frame_fps_prog.y
        #define fps u.u_time_frame_fps_prog.z
        #define progress u.u_time_frame_fps_prog.w
        #define bass u.u_audio.x
        #define mid u.u_audio.y
        #define treb u.u_audio.z
        #define bass_att u.u_audio_att.x
        #define mid_att u.u_audio_att.y
        #define treb_att u.u_audio_att.z
        #define aspect u.u_aspect
        #define texsize u.u_texsize
        #define roam_cos u.u_roam_cos
        #define roam_sin u.u_roam_sin
        #define slow_roam_cos u.u_slow_roam_cos
        #define slow_roam_sin u.u_slow_roam_sin
        #define hue_shader u.u_hue_shader
        #define rand_frame u.u_rand_frame
        #define rand_preset u.u_rand_preset
        #define q1 u.u_q1_4.x
        #define q2 u.u_q1_4.y
        #define q3 u.u_q1_4.z
        #define q4 u.u_q1_4.w
        #define q5 u.u_q5_8.x
        #define q6 u.u_q5_8.y
        #define q7 u.u_q5_8.z
        #define q8 u.u_q5_8.w
        #define q9 u.u_q9_12.x
        #define q10 u.u_q9_12.y
        #define q11 u.u_q9_12.z
        #define q12 u.u_q9_12.w
        #define q13 u.u_q13_16.x
        #define q14 u.u_q13_16.y
        #define q15 u.u_q13_16.z
        #define q16 u.u_q13_16.w
        #define q17 u.u_q17_20.x
        #define q18 u.u_q17_20.y
        #define q19 u.u_q17_20.z
        #define q20 u.u_q17_20.w
        #define q21 u.u_q21_24.x
        #define q22 u.u_q21_24.y
        #define q23 u.u_q21_24.z
        #define q24 u.u_q21_24.w
        #define q25 u.u_q25_28.x
        #define q26 u.u_q25_28.y
        #define q27 u.u_q25_28.z
        #define q28 u.u_q25_28.w
        #define q29 u.u_q29_32.x
        #define q30 u.u_q29_32.y
        #define q31 u.u_q29_32.z
        #define q32 u.u_q29_32.w

        MSL

        @helpers.each do |h|
          h_scope = base_scope
          p_list = ["MD_P"]
          h.params.each do |(pt, pn)|
            h_scope[pn] = pt
            p_list << "#{type_str(pt, Lang::MSL)} #{safe_ident(pn)}"
          end
          io << "static inline #{type_str(h.ret_type, Lang::MSL)} #{safe_ident(h.name)}(#{p_list.join(", ")}) {\n"
          emit_stmt(io, h.body, h_scope, Lang::MSL, 1, h.ret_type)
          io << "}\n"
        end

        io << <<-MSL

        fragment float4 milkdrop_fragment(
          MilkdropIn in [[stage_in]],
          constant Draw2D_std140& draw [[buffer(2)]],
          constant MilkdropParams& u [[buffer(4)]],
          texture2d<float> tex_main [[texture(0)]],
          sampler samp_main [[sampler(0)]],
          texture2d<float> tex_blur [[texture(1)]],
          sampler samp_blur [[sampler(1)]],
          texture2d<float> tex_noise [[texture(5)]],
          sampler samp_noise [[sampler(5)]]
        ) {
        MSL
        if @is_warp
          io << "  float2 uv = in.uv;\n"
          io << "  float2 uv_orig = in.uv_orig;\n"
        else
          io << "  float2 uv = in.uv;\n"
          io << "  float2 uv_orig = in.uv;\n"
        end
        io << "  float2 md_d = (uv_orig - float2(0.5)) * 2.0;\n"
        io << "  float rad = length(md_d);\n"
        io << "  float ang = atan2(md_d.y, md_d.x);\n"
        io << "  float3 ret = float3(0.0);\n"

        scope = base_scope
        @global_decls.each { |d| emit_stmt(io, d, scope, Lang::MSL, 1, nil) }
        body_stmts.each { |s| emit_stmt(io, s, scope, Lang::MSL, 1, nil) }

        io << "  return float4(saturate(ret), 1.0);\n"
        io << "}\n"
        io.to_s
      end

      private def indent_str(level : Int32) : String
        "  " * level
      end

      private def emit_stmt(io : String::Builder, stmt : GStmt, scope : Hash(String, ValType), lang : Lang, ind : Int32, ret_type : ValType?) : Nil
        pad = indent_str(ind)
        case stmt
        when GDeclStmt
          stmt.vars.each do |(vname, init_e)|
            next if readonly_builtin?(vname)
            sname = safe_ident(vname)
            already_declared = scope.has_key?(vname)
            if init_e
              code, et = emit_expr(init_e, scope, lang)
              coerced = coerce(code, et, stmt.type, lang)
              if already_declared
                io << "#{pad}#{sname} = #{coerce(code, et, scope[vname], lang)};\n"
              else
                scope[vname] = stmt.type
                io << "#{pad}#{type_str(stmt.type, lang)} #{sname} = #{coerced};\n"
              end
            else
              unless already_declared
                scope[vname] = stmt.type
                io << "#{pad}#{type_str(stmt.type, lang)} #{sname} = #{zero_lit(stmt.type, lang)};\n"
              end
            end
          end
        when GExprStmt
          code, _ = emit_expr(stmt.expr, scope, lang)
          io << "#{pad}#{code};\n"
        when GReturnStmt
          if e = stmt.expr
            code, et = emit_expr(e, scope, lang)
            target = ret_type || et
            io << "#{pad}return #{coerce(code, et, target, lang)};\n"
          else
            io << "#{pad}return;\n"
          end
        when GBlockStmt
          inner = scope.dup
          io << "#{pad}{\n"
          stmt.stmts.each { |s| emit_stmt(io, s, inner, lang, ind + 1, ret_type) }
          io << "#{pad}}\n"
        when GIfStmt
          ccode, ct = emit_expr(stmt.cond, scope, lang)
          io << "#{pad}if (#{coerce(ccode, ct, ValType::Bool, lang)}) {\n"
          emit_stmt(io, stmt.then_s, scope.dup, lang, ind + 1, ret_type)
          if es = stmt.else_s
            io << "#{pad}} else {\n"
            emit_stmt(io, es, scope.dup, lang, ind + 1, ret_type)
          end
          io << "#{pad}}\n"
        when GForStmt
          loop_scope = scope.dup
          io << "#{pad}{\n"
          if init_s = stmt.init
            emit_stmt(io, init_s, loop_scope, lang, ind + 1, ret_type)
          end
          cond_code = if ce = stmt.cond
                        cc, ct = emit_expr(ce, loop_scope, lang)
                        coerce(cc, ct, ValType::Bool, lang)
                      else
                        "true"
                      end
          step_code = if se = stmt.step
                        sc, _ = emit_expr(se, loop_scope, lang)
                        sc
                      else
                        ""
                      end
          io << "#{pad}  for (int md_guard = 0; md_guard < 64 && (#{cond_code}); md_guard++#{step_code.empty? ? "" : ", (#{step_code})"}) {\n"
          emit_stmt(io, stmt.body, loop_scope.dup, lang, ind + 2, ret_type)
          io << "#{pad}  }\n"
          io << "#{pad}}\n"
        end
      end

      private def emit_expr(expr : GExpr, scope : Hash(String, ValType), lang : Lang) : Tuple(String, ValType)
        case expr
        when GLit
          {expr.text, expr.type}
        when GVar
          if vt = scope[expr.name]?
            {safe_ident(expr.name), vt}
          else
            # Undeclared variable in preset -> treat as 0.0 float rather than failing GPU compile
            {"0.0", ValType::Float}
          end
        when GSwizzle
          tc, tt = emit_expr(expr.target, scope, lang)
          if tt.scalar?
            swiz_type = ValType.for_dim(expr.swiz.size)
            {coerce(tc, tt, swiz_type, lang), swiz_type}
          else
            swiz_type = ValType.for_dim(expr.swiz.size)
            {"(#{tc}).#{expr.swiz}", swiz_type}
          end
        when GIndex
          tc, tt = emit_expr(expr.target, scope, lang)
          ic, it = emit_expr(expr.index, scope, lang)
          idx_code = "int(#{coerce(ic, it, ValType::Float, lang)})"
          if tt.mat?
            res_t = tt == ValType::Mat2 ? ValType::Vec2 : ValType::Vec3
            {"(#{tc})[#{idx_code}]", res_t}
          elsif tt.vec?
            {"(#{tc})[#{idx_code}]", ValType::Float}
          else
            {tc, ValType::Float}
          end
        when GUnary
          oc, ot = emit_expr(expr.operand, scope, lang)
          case expr.op
          when :neg
            if ot == ValType::Bool
              {"(-#{coerce(oc, ot, ValType::Float, lang)})", ValType::Float}
            else
              {"(-(#{oc}))", ot}
            end
          when :not then {"(!#{coerce(oc, ot, ValType::Bool, lang)})", ValType::Bool}
          else           {oc, ot}
          end
        when GBin
          lc, lt = emit_expr(expr.lhs, scope, lang)
          rc, rt = emit_expr(expr.rhs, scope, lang)
          case expr.op
          when :and
            {"(#{coerce(lc, lt, ValType::Bool, lang)} && #{coerce(rc, rt, ValType::Bool, lang)})", ValType::Bool}
          when :or
            {"(#{coerce(lc, lt, ValType::Bool, lang)} || #{coerce(rc, rt, ValType::Bool, lang)})", ValType::Bool}
          when :lt, :le, :gt, :ge, :eq, :ne
            op_s = case expr.op
                   when :lt then "<"
                   when :le then "<="
                   when :gt then ">"
                   when :ge then ">="
                   when :eq then "=="
                   else          "!="
                   end
            {"(#{coerce(lc, lt, ValType::Float, lang)} #{op_s} #{coerce(rc, rt, ValType::Float, lang)})", ValType::Bool}
          when :mod
            if lt == ValType::Bool
              lc = coerce(lc, lt, ValType::Float, lang)
              lt = ValType::Float
            end
            if rt == ValType::Bool
              rc = coerce(rc, rt, ValType::Float, lang)
              rt = ValType::Float
            end
            res_t = unify_vec(lt, rt)
            a = coerce(lc, lt, res_t, lang)
            b = coerce(rc, rt, res_t, lang)
            fn = lang.glsl? ? "mod" : "fmod"
            {"#{fn}(#{a}, #{b})", res_t}
          else
            if lt == ValType::Bool
              lc = coerce(lc, lt, ValType::Float, lang)
              lt = ValType::Float
            end
            if rt == ValType::Bool
              rc = coerce(rc, rt, ValType::Float, lang)
              rt = ValType::Float
            end
            op_s = case expr.op
                   when :add then "+"
                   when :sub then "-"
                   when :mul then "*"
                   when :div then "/"
                   else           "+"
                   end
            if lt.mat? || rt.mat?
              {"((#{lc}) #{op_s} (#{rc}))", lt.mat? ? lt : rt}
            else
              res_t = unify_vec(lt, rt)
              a = lt == ValType::Float && res_t.vec? ? lc : coerce(lc, lt, res_t, lang)
              b = rt == ValType::Float && res_t.vec? ? rc : coerce(rc, rt, res_t, lang)
              {"((#{a}) #{op_s} (#{b}))", res_t}
            end
          end
        when GTernary
          cc, ct = emit_expr(expr.cond, scope, lang)
          tc, tt = emit_expr(expr.then_e, scope, lang)
          ec, et = emit_expr(expr.else_e, scope, lang)
          res_t = unify_vec(tt, et)
          {"(#{coerce(cc, ct, ValType::Bool, lang)} ? #{coerce(tc, tt, res_t, lang)} : #{coerce(ec, et, res_t, lang)})", res_t}
        when GAssign
          # If variable isn't in scope or is a read-only uniform/constant, emit a safe no-op
          var_t = scope[expr.name]?
          return {"0.0", ValType::Float} unless var_t
          if readonly_builtin?(expr.name)
            return {"0.0", ValType::Float}
          end
          sname = safe_ident(expr.name)
          target_t = if sw = expr.swiz
                       ValType.for_dim(sw.size)
                     else
                       var_t
                     end
          rc, rt = emit_expr(expr.rhs, scope, lang)
          lhs_code = expr.swiz ? "#{sname}.#{expr.swiz}" : sname
          rhs_code = coerce(rc, rt, target_t, lang)
          op_s = case expr.op
                 when :set then "="
                 when :add then "+="
                 when :sub then "-="
                 when :mul then "*="
                 when :div then "/="
                 else           "="
                 end
          {"(#{lhs_code} #{op_s} #{rhs_code})", target_t}
        when GCtor
          emit_ctor(expr.type, expr.args, scope, lang)
        when GCall
          emit_call(expr, scope, lang)
        else
          {"0.0", ValType::Float}
        end
      end

      private def emit_ctor(vtype : ValType, args : Array(GExpr), scope : Hash(String, ValType), lang : Lang) : Tuple(String, ValType)
        return {zero_lit(vtype, lang), vtype} if args.empty?
        if args.size == 1
          c, t = emit_expr(args[0], scope, lang)
          return {coerce(c, t, vtype, lang), vtype}
        end
        emitted = args.map { |a| emit_expr(a, scope, lang) }
        # Ensure we don't pass too many components or bools to vector constructors
        needed = vtype.dim
        parts = [] of String
        count = 0
        emitted.each do |(c, t)|
          break if count >= needed
          c2 = t == ValType::Bool ? "((#{c}) ? 1.0 : 0.0)" : c
          d = t == ValType::Bool ? 1 : t.dim
          if count + d <= needed
            parts << c2
            count += d
          else
            rem = needed - count
            parts << coerce(c2, t, ValType.for_dim(rem), lang)
            count += rem
          end
        end
        while count < needed
          parts << "0.0"
          count += 1
        end
        {"#{type_str(vtype, lang)}(#{parts.join(", ")})", vtype}
      end

      private def emit_call(call : GCall, scope : Hash(String, ValType), lang : Lang) : Tuple(String, ValType)
        ctx_prefix = lang.msl? ? "MD_A, " : ""
        name = call.name
        args = call.args

        case name
        when "GetPixel", "getpixel", "GetMain", "getmain"
          return {zero_lit(ValType::Vec3, lang), ValType::Vec3} if args.empty?
          uc, ut = emit_expr(args[0], scope, lang)
          {"md_tex_main(#{ctx_prefix}#{coerce(uc, ut, ValType::Vec2, lang)}).xyz", ValType::Vec3}
        when "GetBlur1", "getblur1"
          return {zero_lit(ValType::Vec3, lang), ValType::Vec3} if args.empty?
          uc, ut = emit_expr(args[0], scope, lang)
          {"md_blur1(#{ctx_prefix}#{coerce(uc, ut, ValType::Vec2, lang)})", ValType::Vec3}
        when "GetBlur2", "getblur2"
          return {zero_lit(ValType::Vec3, lang), ValType::Vec3} if args.empty?
          uc, ut = emit_expr(args[0], scope, lang)
          {"md_blur2(#{ctx_prefix}#{coerce(uc, ut, ValType::Vec2, lang)})", ValType::Vec3}
        when "GetBlur3", "getblur3"
          return {zero_lit(ValType::Vec3, lang), ValType::Vec3} if args.empty?
          uc, ut = emit_expr(args[0], scope, lang)
          {"md_blur3(#{ctx_prefix}#{coerce(uc, ut, ValType::Vec2, lang)})", ValType::Vec3}
        when "tex2D", "tex2d"
          return {zero_lit(ValType::Vec4, lang), ValType::Vec4} if args.size < 2
          uc, ut = emit_expr(args[1], scope, lang)
          uv_s = coerce(uc, ut, ValType::Vec2, lang)
          case call.sampler_hint
          when :blur1   then {"#{type_str(ValType::Vec4, lang)}(md_blur1(#{ctx_prefix}#{uv_s}), 1.0)", ValType::Vec4}
          when :blur2   then {"#{type_str(ValType::Vec4, lang)}(md_blur2(#{ctx_prefix}#{uv_s}), 1.0)", ValType::Vec4}
          when :blur3   then {"#{type_str(ValType::Vec4, lang)}(md_blur3(#{ctx_prefix}#{uv_s}), 1.0)", ValType::Vec4}
          when :noise   then {"md_noise2d(#{ctx_prefix}#{uv_s})", ValType::Vec4}
          when :pw_main then {"md_tex_pw_main(#{ctx_prefix}#{uv_s})", ValType::Vec4}
          when :fc_main then {"md_tex_fc_main(#{ctx_prefix}#{uv_s})", ValType::Vec4}
          else               {"md_tex_main(#{ctx_prefix}#{uv_s})", ValType::Vec4}
          end
        when "tex3D", "tex3d"
          return {zero_lit(ValType::Vec4, lang), ValType::Vec4} if args.size < 2
          uc, ut = emit_expr(args[1], scope, lang)
          {"md_noise3d(#{ctx_prefix}#{coerce(uc, ut, ValType::Vec3, lang)})", ValType::Vec4}
        when "lum"
          return {"0.0", ValType::Float} if args.empty?
          cc, ct = emit_expr(args[0], scope, lang)
          {"md_lum(#{coerce(cc, ct, ValType::Vec3, lang)})", ValType::Float}
        when "mul"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          if at == ValType::Mat2 && bt == ValType::Vec2
            {"((#{bc}) * (#{ac}))", ValType::Vec2}
          elsif at == ValType::Vec2 && bt == ValType::Mat2
            {"((#{bc}) * (#{ac}))", ValType::Vec2}
          elsif at == ValType::Mat3 && bt == ValType::Vec3
            {"((#{bc}) * (#{ac}))", ValType::Vec3}
          elsif at == ValType::Vec3 && bt == ValType::Mat3
            {"((#{bc}) * (#{ac}))", ValType::Vec3}
          elsif at.mat? && bt.mat?
            {"((#{bc}) * (#{ac}))", at}
          else
            res_t = unify_vec(at, bt)
            {"((#{coerce(ac, at, res_t, lang)}) * (#{coerce(bc, bt, res_t, lang)}))", res_t}
          end
        when "saturate"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          if lang.msl?
            {"saturate(#{ac})", at}
          else
            {"clamp(#{ac}, #{zero_lit(at, lang)}, #{coerce("1.0", ValType::Float, at, lang)})", at}
          end
        when "frac", "fract"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"fract(#{ac})", at}
        when "rsqrt"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          fn = lang.glsl? ? "inversesqrt" : "rsqrt"
          {"#{fn}(max(#{ac}, #{coerce("1e-6", ValType::Float, at, lang)}))", at}
        when "rcp"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"(#{coerce("1.0", ValType::Float, at, lang)} / (#{ac}))", at}
        when "sqrt"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"sqrt(max(#{ac}, #{zero_lit(at, lang)}))", at}
        when "log", "log2"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"#{name}(max(#{ac}, #{coerce("1e-6", ValType::Float, at, lang)}))", at}
        when "log10"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          if lang.msl?
            {"log10(max(#{ac}, #{coerce("1e-6", ValType::Float, at, lang)}))", at}
          else
            {"(log(max(#{ac}, #{coerce("1e-6", ValType::Float, at, lang)})) * 0.4342944819)", at}
          end
        when "pow"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          a = coerce(ac, at, res_t, lang)
          b = coerce(bc, bt, res_t, lang)
          {"pow(max(abs(#{a}), #{coerce("1e-6", ValType::Float, res_t, lang)}), #{b})", res_t}
        when "atan2"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          fn = lang.glsl? ? "atan" : "atan2"
          {"#{fn}(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)})", res_t}
        when "fmod"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          fn = lang.glsl? ? "mod" : "fmod"
          {"#{fn}(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)})", res_t}
        when "lerp", "mix"
          return {"0.0", ValType::Float} if args.size < 3
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          tc, tt = emit_expr(args[2], scope, lang)
          res_t = unify_vec(unify_vec(at, bt), tt)
          {"mix(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)}, #{coerce(tc, tt, res_t, lang)})", res_t}
        when "clamp", "smoothstep"
          return {"0.0", ValType::Float} if args.size < 3
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          cc, ct = emit_expr(args[2], scope, lang)
          res_t = unify_vec(unify_vec(at, bt), ct)
          {"#{name}(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)}, #{coerce(cc, ct, res_t, lang)})", res_t}
        when "mad"
          return {"0.0", ValType::Float} if args.size < 3
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          cc, ct = emit_expr(args[2], scope, lang)
          res_t = unify_vec(unify_vec(at, bt), ct)
          {"((#{coerce(ac, at, res_t, lang)}) * (#{coerce(bc, bt, res_t, lang)}) + (#{coerce(cc, ct, res_t, lang)}))", res_t}
        when "min", "max", "step"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          {"#{name}(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)})", res_t}
        when "dot", "distance"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          if res_t.scalar?
            fn = name == "dot" ? "((#{ac}) * (#{bc}))" : "abs((#{ac}) - (#{bc}))"
            {fn, ValType::Float}
          else
            {"#{name}(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)})", ValType::Float}
          end
        when "length"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          at.scalar? ? {"abs(#{ac})", ValType::Float} : {"length(#{ac})", ValType::Float}
        when "normalize"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          at.scalar? ? {"sign(#{ac})", ValType::Float} : {"normalize(#{ac})", at}
        when "cross"
          return {zero_lit(ValType::Vec3, lang), ValType::Vec3} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          {"cross(#{coerce(ac, at, ValType::Vec3, lang)}, #{coerce(bc, bt, ValType::Vec3, lang)})", ValType::Vec3}
        when "reflect"
          return {"0.0", ValType::Float} if args.size < 2
          ac, at = emit_expr(args[0], scope, lang)
          bc, bt = emit_expr(args[1], scope, lang)
          res_t = unify_vec(at, bt)
          {"reflect(#{coerce(ac, at, res_t, lang)}, #{coerce(bc, bt, res_t, lang)})", res_t}
        when "ddx", "dFdx"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          fn = lang.glsl? ? "dFdx" : "dfdx"
          {"#{fn}(#{ac})", at}
        when "ddy", "dFdy"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          fn = lang.glsl? ? "dFdy" : "dfdy"
          {"#{fn}(#{ac})", at}
        when "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
             "abs", "exp", "exp2", "floor", "ceil", "round", "sign"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"#{name}(#{ac})", at}
        when "radians"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"((#{ac}) * 0.01745329252)", at}
        when "degrees"
          return {"0.0", ValType::Float} if args.empty?
          ac, at = emit_expr(args[0], scope, lang)
          {"((#{ac}) * 57.2957795131)", at}
        else
          if ret_t = @helper_types[name]?
            helper = @helpers.find { |h| h.name == name }
            emitted_args = [] of String
            emitted_args << "MD_A" if lang.msl?
            if helper
              helper.params.each_with_index do |(pt, _), i|
                if i < args.size
                  ac, at = emit_expr(args[i], scope, lang)
                  emitted_args << coerce(ac, at, pt, lang)
                else
                  emitted_args << zero_lit(pt, lang)
                end
              end
            else
              args.each do |a|
                ac, _ = emit_expr(a, scope, lang)
                emitted_args << ac
              end
            end
            {"#{safe_ident(name)}(#{emitted_args.join(", ")})", ret_t}
          else
            # Unknown function -> pass through first arg or 0.0
            args.empty? ? {"0.0", ValType::Float} : emit_expr(args[0], scope, lang)
          end
        end
      end
    end
  end
end
