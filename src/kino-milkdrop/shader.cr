module Milkdrop
  # Pure-Crystal HLSL subset compiler and per-pixel evaluator for MilkDrop 2
  # `warp_` and `comp_` shaders.
  #
  # Supports `#define` macros (object-like and function-like), helper functions
  # with `return`, `shader_body { ... }`, `float`/`float1`/`float2`/`float3`/
  # `float4`/`float2x2`/`float3x3` declarations and constructors, component
  # swizzles (read and write), arithmetic/comparison/ternary/comma operators,
  # `if`/`else`/`for`, `GetPixel`, `GetBlur1`/`2`/`3`, `tex2D`, `tex3D`,
  # `sampler_main`/`pw_main`/`fc_main`/`noise_lq`/`noise_mq`/`noise_hq`/
  # `noisevol_lq`/`noisevol_hq`, `mul`, `lum`, `ddx`/`ddy`, and standard HLSL
  # math functions (`sin`, `cos`, `lerp`, `saturate`, `clamp`, `pow`, `length`,
  # `dot`, `normalize`, `smoothstep`, etc.).
  module Shader
    NOISE_SIZE = 256

    # Deterministic tileable 256×256 RGBA8 noise texture shared by CPU and GPU shaders.
    @@noise_bytes : Bytes? = nil

    def self.noise_bytes : Bytes
      @@noise_bytes ||= begin
        rng = Random.new(0x4D49_4C4B_u64)
        bytes = Bytes.new(NOISE_SIZE * NOISE_SIZE * 4)
        bytes.size.times { |i| bytes[i] = rng.rand(256).to_u8 }
        bytes
      end
    end

    # Preprocesses MilkDrop HLSL source: strips comments, expands `#define`
    # object-like and function-like macros, and removes unsupported `#` directives.
    def self.preprocess(source : String) : String
      return "" if source.blank?

      # Strip block comments /* ... */ and line comments // ...
      cleaned = strip_comments(source)

      # Collect #define macros and non-directive lines
      obj_macros = {} of String => String
      fn_macros = {} of String => Tuple(Array(String), String)
      body_lines = [] of String

      lines = cleaned.lines
      i = 0
      while i < lines.size
        line = lines[i]
        # Handle line continuations (\ at end of line)
        while line.rstrip.ends_with?('\\') && i + 1 < lines.size
          line = line.rstrip.rchop('\\') + " " + lines[i + 1]
          i += 1
        end
        i += 1

        stripped = line.lstrip
        if stripped.starts_with?('#')
          if stripped.starts_with?("#define")
            rest = stripped[7..].lstrip
            if m = rest.match(/\A([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s*(.*)\z/)
              name = m[1]
              params = m[2].split(',').map(&.strip).reject(&.empty?)
              replacement = m[3].strip
              fn_macros[name] = {params, replacement} unless name.empty?
            elsif m = rest.match(/\A([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?\z/)
              name = m[1]
              replacement = (m[2]? || "").strip
              obj_macros[name] = replacement unless name.empty?
            end
          end
          # Drop all preprocessor lines (#define, #ifdef, #endif, #pragma, etc.)
          next
        end
        body_lines << line
      end

      result = body_lines.join("\n")
      return result if obj_macros.empty? && fn_macros.empty?

      # Expand macros up to 4 passes to handle nested definitions
      4.times do
        changed = false
        fn_macros.each do |name, (params, repl)|
          expanded = expand_fn_macro(result, name, params, repl)
          if expanded != result
            result = expanded
            changed = true
          end
        end
        obj_macros.each do |name, repl|
          expanded = replace_ident(result, name, repl)
          if expanded != result
            result = expanded
            changed = true
          end
        end
        break unless changed
      end

      result
    end

    private def self.strip_comments(src : String) : String
      io = String::Builder.new(src.bytesize)
      i = 0
      n = src.size
      while i < n
        c = src[i]
        if c == '/' && i + 1 < n && src[i + 1] == '/'
          i += 2
          while i < n && src[i] != '\n'
            i += 1
          end
        elsif c == '/' && i + 1 < n && src[i + 1] == '*'
          i += 2
          while i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')
            io << '\n' if src[i] == '\n'
            i += 1
          end
          i += 2
        else
          io << c
          i += 1
        end
      end
      io.to_s
    end

    private def self.replace_ident(src : String, name : String, repl : String) : String
      return src unless src.includes?(name)
      io = String::Builder.new(src.bytesize)
      i = 0
      n = src.size
      m = name.size
      while i < n
        if src[i].ascii_letter? || src[i] == '_'
          start = i
          i += 1
          while i < n && (src[i].ascii_alphanumeric? || src[i] == '_')
            i += 1
          end
          tok = src[start...i]
          # Do not replace field/swizzle accesses after '.'
          prev_dot = start > 0 && src[start - 1] == '.'
          if !prev_dot && tok.size == m && tok == name
            io << repl
          else
            io << tok
          end
        else
          io << src[i]
          i += 1
        end
      end
      io.to_s
    end

    private def self.expand_fn_macro(src : String, name : String, params : Array(String), repl : String) : String
      return src unless src.includes?(name)
      io = String::Builder.new(src.bytesize)
      i = 0
      n = src.size
      while i < n
        if src[i].ascii_letter? || src[i] == '_'
          start = i
          i += 1
          while i < n && (src[i].ascii_alphanumeric? || src[i] == '_')
            i += 1
          end
          tok = src[start...i]
          prev_dot = start > 0 && src[start - 1] == '.'
          if !prev_dot && tok == name
            j = i
            while j < n && src[j].whitespace?
              j += 1
            end
            if j < n && src[j] == '('
              args, after = parse_macro_args(src, j + 1)
              if args && args.size == params.size
                sub = repl
                params.each_with_index do |p, idx|
                  sub = replace_ident(sub, p, "(#{args[idx]})")
                end
                io << sub
                i = after
                next
              end
            end
          end
          io << tok
        else
          io << src[i]
          i += 1
        end
      end
      io.to_s
    end

    private def self.parse_macro_args(src : String, start : Int32) : Tuple(Array(String)?, Int32)
      args = [] of String
      cur = String::Builder.new
      depth = 0
      i = start
      n = src.size
      while i < n
        c = src[i]
        if c == '('
          depth += 1
          cur << c
        elsif c == ')'
          if depth == 0
            s = cur.to_s.strip
            args << s unless s.empty? && args.empty?
            return {args, i + 1}
          end
          depth -= 1
          cur << c
        elsif c == ',' && depth == 0
          args << cur.to_s.strip
          cur = String::Builder.new
        else
          cur << c
        end
        i += 1
      end
      {nil, start}
    end

    struct Vec4
      getter x : Float32
      getter y : Float32
      getter z : Float32
      getter w : Float32
      getter dim : Int32

      def initialize(@x : Float32 = 0.0_f32, @y : Float32 = 0.0_f32, @z : Float32 = 0.0_f32, @w : Float32 = 0.0_f32, @dim : Int32 = 1)
      end

      def self.scalar(v : Float32) : Vec4
        new(v, v, v, v, 1)
      end

      def self.v2(x : Float32, y : Float32) : Vec4
        new(x, y, 0.0_f32, 0.0_f32, 2)
      end

      def self.v3(x : Float32, y : Float32, z : Float32) : Vec4
        new(x, y, z, 0.0_f32, 3)
      end

      def self.v4(x : Float32, y : Float32, z : Float32, w : Float32) : Vec4
        new(x, y, z, w, 4)
      end

      @[AlwaysInline]
      def comp(i : Int32) : Float32
        case i
        when 0 then @x
        when 1 then @y
        when 2 then @z
        else        @w
        end
      end

      @[AlwaysInline]
      def truthy? : Bool
        @x.abs > 1e-6_f32
      end

      @[AlwaysInline]
      def swizzle(mask : Slice(Int32)) : Vec4
        case mask.size
        when 1
          Vec4.scalar(comp(mask[0]))
        when 2
          Vec4.v2(comp(mask[0]), comp(mask[1]))
        when 3
          Vec4.v3(comp(mask[0]), comp(mask[1]), comp(mask[2]))
        else
          Vec4.v4(comp(mask[0]), comp(mask[1]), comp(mask[2]), comp(mask[3]))
        end
      end

      @[AlwaysInline]
      def with_swizzle(mask : Slice(Int32), val : Vec4) : Vec4
        cx, cy, cz, cw = @x, @y, @z, @w
        mask.each_with_index do |dst_idx, src_idx|
          v = val.dim == 1 ? val.x : val.comp(src_idx)
          case dst_idx
          when 0 then cx = v
          when 1 then cy = v
          when 2 then cz = v
          when 3 then cw = v
          end
        end
        Vec4.new(cx, cy, cz, cw, @dim)
      end

      @[AlwaysInline]
      def unary_neg : Vec4
        Vec4.new(-@x, -@y, -@z, -@w, @dim)
      end

      @[AlwaysInline]
      def map(& : Float32 -> Float32) : Vec4
        if @dim == 1
          Vec4.scalar(yield @x)
        else
          Vec4.new(yield(@x), yield(@y), yield(@z), yield(@w), @dim)
        end
      end

      @[AlwaysInline]
      def self.binop(a : Vec4, b : Vec4, & : Float32, Float32 -> Float32) : Vec4
        dim = if a.dim == 1
                b.dim
              elsif b.dim == 1
                a.dim
              else
                a.dim < b.dim ? a.dim : b.dim
              end
        if dim == 1
          Vec4.scalar(yield(a.x, b.x))
        else
          ax, ay, az, aw = a.dim == 1 ? {a.x, a.x, a.x, a.x} : {a.x, a.y, a.z, a.w}
          bx, by, bz, bw = b.dim == 1 ? {b.x, b.x, b.x, b.x} : {b.x, b.y, b.z, b.w}
          Vec4.new(yield(ax, bx), yield(ay, by), yield(az, bz), yield(aw, bw), dim)
        end
      end
    end

    # Holds the source framebuffer, noise buffer, and lazily computed blur mip levels.
    class SampleEnv
      getter width : Int32
      getter height : Int32
      getter main : Bytes
      property wrap : Bool
      @blur1 : Bytes? = nil
      @blur2 : Bytes? = nil
      @blur3 : Bytes? = nil
      @noise : Bytes

      def initialize(@main : Bytes, @width : Int32, @height : Int32, @wrap : Bool = true)
        @noise = Shader.noise_bytes
      end

      def prepare_blurs!(need1 : Bool, need2 : Bool, need3 : Bool) : Nil
        return unless need1 || need2 || need3
        @blur1 = box_blur(@main, @width, @height, 2)
        return unless need2 || need3
        @blur2 = box_blur(@blur1.not_nil!, @width, @height, 4)
        return unless need3
        @blur3 = box_blur(@blur2.not_nil!, @width, @height, 8)
      end

      @[AlwaysInline]
      def sample(buf : Bytes, u : Float32, v : Float32, *, clamp_edge : Bool = false, point : Bool = false, w : Int32 = @width, h : Int32 = @height) : Vec4
        su = u.finite? ? u : 0.0_f32
        sv = v.finite? ? v : 0.0_f32
        if @wrap && !clamp_edge
          su = su - su.floor
          sv = sv - sv.floor
        else
          su = su.clamp(0.0_f32, 1.0_f32)
          sv = sv.clamp(0.0_f32, 1.0_f32)
        end

        ptr = buf.to_unsafe
        inv255 = 1.0_f32 / 255.0_f32

        if point
          ix = (su * (w - 1).to_f32).round.to_i.clamp(0, w - 1)
          iy = (sv * (h - 1).to_f32).round.to_i.clamp(0, h - 1)
          idx = (iy * w + ix) * 4
          return Vec4.v4(ptr[idx] * inv255, ptr[idx + 1] * inv255, ptr[idx + 2] * inv255, ptr[idx + 3] * inv255)
        end

        fx = su * (w - 1).to_f32
        fy = sv * (h - 1).to_f32
        ix = fx.to_i.clamp(0, {w - 2, 0}.max)
        iy = fy.to_i.clamp(0, {h - 2, 0}.max)
        tx = fx - ix
        ty = fy - iy

        i00 = (iy * w + ix) * 4
        i10 = w > 1 ? i00 + 4 : i00
        i01 = h > 1 ? i00 + w * 4 : i00
        i11 = (w > 1 && h > 1) ? i01 + 4 : i01

        w00 = (1.0_f32 - tx) * (1.0_f32 - ty)
        w10 = tx * (1.0_f32 - ty)
        w01 = (1.0_f32 - tx) * ty
        w11 = tx * ty

        r = (ptr[i00] * w00 + ptr[i10] * w10 + ptr[i01] * w01 + ptr[i11] * w11) * inv255
        g = (ptr[i00 + 1] * w00 + ptr[i10 + 1] * w10 + ptr[i01 + 1] * w01 + ptr[i11 + 1] * w11) * inv255
        b = (ptr[i00 + 2] * w00 + ptr[i10 + 2] * w10 + ptr[i01 + 2] * w01 + ptr[i11 + 2] * w11) * inv255
        a = (ptr[i00 + 3] * w00 + ptr[i10 + 3] * w10 + ptr[i01 + 3] * w01 + ptr[i11 + 3] * w11) * inv255
        Vec4.v4(r, g, b, a)
      end

      @[AlwaysInline]
      def sample_main(u : Float32, v : Float32, *, clamp_edge : Bool = false, point : Bool = false) : Vec4
        c = sample(@main, u, v, clamp_edge: clamp_edge, point: point)
        Vec4.v3(c.x, c.y, c.z)
      end

      @[AlwaysInline]
      def sample_blur(level : Int32, u : Float32, v : Float32) : Vec4
        buf = case level
              when 1 then @blur1 || @main
              when 2 then @blur2 || @blur1 || @main
              else        @blur3 || @blur2 || @blur1 || @main
              end
        c = sample(buf, u, v, clamp_edge: true)
        Vec4.v3(c.x, c.y, c.z)
      end

      @[AlwaysInline]
      def sample_noise(u : Float32, v : Float32) : Vec4
        su = u.finite? ? (u - u.floor) : 0.0_f32
        sv = v.finite? ? (v - v.floor) : 0.0_f32
        sample(@noise, su, sv, clamp_edge: false, w: NOISE_SIZE, h: NOISE_SIZE)
      end

      @[AlwaysInline]
      def sample_noise3d(u : Float32, v : Float32, z : Float32) : Vec4
        zf = z.finite? ? (z * 32.0_f32) : 0.0_f32
        z0 = zf.floor
        zt = zf - z0
        z1 = z0 + 1.0_f32
        c0 = sample_noise(u + z0 * 0.1731_f32, v + z0 * 0.3173_f32)
        c1 = sample_noise(u + z1 * 0.1731_f32, v + z1 * 0.3173_f32)
        Vec4.v4(
          c0.x + (c1.x - c0.x) * zt,
          c0.y + (c1.y - c0.y) * zt,
          c0.z + (c1.z - c0.z) * zt,
          c0.w + (c1.w - c0.w) * zt,
        )
      end

      private def box_blur(src : Bytes, w : Int32, h : Int32, radius : Int32) : Bytes
        r = radius.clamp(1, {w, h}.min // 2)
        tmp = Bytes.new(src.size, 0_u8)
        dst = Bytes.new(src.size, 0_u8)
        inv = 1.0_f32 / (r * 2 + 1).to_f32

        # Horizontal pass
        h.times do |y|
          row = y * w * 4
          w.times do |x|
            sr = 0.0_f32; sg = 0.0_f32; sb = 0.0_f32
            (-r).upto(r) do |dx|
              sx = (x + dx).clamp(0, w - 1)
              idx = row + sx * 4
              sr += src[idx].to_f32
              sg += src[idx + 1].to_f32
              sb += src[idx + 2].to_f32
            end
            di = row + x * 4
            tmp[di] = (sr * inv).clamp(0.0_f32, 255.0_f32).to_u8
            tmp[di + 1] = (sg * inv).clamp(0.0_f32, 255.0_f32).to_u8
            tmp[di + 2] = (sb * inv).clamp(0.0_f32, 255.0_f32).to_u8
            tmp[di + 3] = 255_u8
          end
        end

        # Vertical pass
        w.times do |x|
          h.times do |y|
            sr = 0.0_f32; sg = 0.0_f32; sb = 0.0_f32
            (-r).upto(r) do |dy|
              sy = (y + dy).clamp(0, h - 1)
              idx = (sy * w + x) * 4
              sr += tmp[idx].to_f32
              sg += tmp[idx + 1].to_f32
              sb += tmp[idx + 2].to_f32
            end
            di = (y * w + x) * 4
            dst[di] = (sr * inv).clamp(0.0_f32, 255.0_f32).to_u8
            dst[di + 1] = (sg * inv).clamp(0.0_f32, 255.0_f32).to_u8
            dst[di + 2] = (sb * inv).clamp(0.0_f32, 255.0_f32).to_u8
            dst[di + 3] = 255_u8
          end
        end

        dst
      end
    end

    # User-defined helper function declared before `shader_body`.
    record HelperFunc, param_slots : Array(Int32), body : Stmt

    # Slot-indexed runtime context for zero-hash-lookup per-pixel shader evaluation.
    class Context
      getter values : Array(Vec4)
      property return_val : Vec4 = Vec4.scalar(0.0_f32)
      property? returned : Bool = false
      getter helpers : Hash(String, HelperFunc)
      @names : Hash(String, Int32)

      def initialize
        @values = [] of Vec4
        @names = {} of String => Int32
        @helpers = {} of String => HelperFunc
      end

      def slot(name : String) : Int32
        @names[name] ||= begin
          idx = @values.size
          @values << Vec4.scalar(0.0_f32)
          idx
        end
      end

      def lookup(name : String) : Int32?
        @names[name]?
      end

      @[AlwaysInline]
      def get(slot : Int32) : Vec4
        @values.unsafe_fetch(slot)
      end

      @[AlwaysInline]
      def set(slot : Int32, val : Vec4) : Nil
        @values.unsafe_put(slot, val)
      end
    end

    # AST Nodes
    abstract class Expr
      abstract def eval(ctx : Context, env : SampleEnv) : Vec4
    end

    abstract class Stmt
      abstract def exec(ctx : Context, env : SampleEnv) : Nil
    end

    private class LitExpr < Expr
      def initialize(@val : Vec4)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        @val
      end
    end

    private class VarExpr < Expr
      def initialize(@slot : Int32)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        ctx.get(@slot)
      end
    end

    private class SwizzleExpr < Expr
      def initialize(@target : Expr, @mask : Slice(Int32))
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        @target.eval(ctx, env).swizzle(@mask)
      end
    end

    private class IndexExpr < Expr
      def initialize(@target : Expr, @index : Expr)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        v = @target.eval(ctx, env)
        idx = @index.eval(ctx, env).x.to_i.clamp(0, 3)
        Vec4.scalar(v.comp(idx))
      end
    end

    private class UnaryExpr < Expr
      def initialize(@op : Symbol, @operand : Expr)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        v = @operand.eval(ctx, env)
        case @op
        when :neg then v.unary_neg
        when :not then Vec4.scalar(v.truthy? ? 0.0_f32 : 1.0_f32)
        else           v
        end
      end
    end

    private class BinExpr < Expr
      def initialize(@op : Symbol, @lhs : Expr, @rhs : Expr)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        a = @lhs.eval(ctx, env)
        case @op
        when :and
          return a.truthy? ? Vec4.scalar(@rhs.eval(ctx, env).truthy? ? 1.0_f32 : 0.0_f32) : Vec4.scalar(0.0_f32)
        when :or
          return a.truthy? ? Vec4.scalar(1.0_f32) : Vec4.scalar(@rhs.eval(ctx, env).truthy? ? 1.0_f32 : 0.0_f32)
        end

        b = @rhs.eval(ctx, env)
        case @op
        when :add then Vec4.binop(a, b) { |x, y| x + y }
        when :sub then Vec4.binop(a, b) { |x, y| x - y }
        when :mul then Vec4.binop(a, b) { |x, y| x * y }
        when :div then Vec4.binop(a, b) { |x, y| y.abs > 1e-12_f32 ? x / y : 0.0_f32 }
        when :mod then Vec4.binop(a, b) { |x, y| y.abs > 1e-12_f32 ? (x - (x / y).floor * y) : 0.0_f32 }
        when :lt  then Vec4.binop(a, b) { |x, y| x < y ? 1.0_f32 : 0.0_f32 }
        when :le  then Vec4.binop(a, b) { |x, y| x <= y ? 1.0_f32 : 0.0_f32 }
        when :gt  then Vec4.binop(a, b) { |x, y| x > y ? 1.0_f32 : 0.0_f32 }
        when :ge  then Vec4.binop(a, b) { |x, y| x >= y ? 1.0_f32 : 0.0_f32 }
        when :eq  then Vec4.binop(a, b) { |x, y| (x - y).abs < 1e-6_f32 ? 1.0_f32 : 0.0_f32 }
        when :ne  then Vec4.binop(a, b) { |x, y| (x - y).abs >= 1e-6_f32 ? 1.0_f32 : 0.0_f32 }
        else           a
        end
      end
    end

    private class TernaryExpr < Expr
      def initialize(@cond : Expr, @then_e : Expr, @else_e : Expr)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        @cond.eval(ctx, env).truthy? ? @then_e.eval(ctx, env) : @else_e.eval(ctx, env)
      end
    end

    private class AssignExpr < Expr
      def initialize(@slot : Int32, @mask : Slice(Int32)?, @op : Symbol, @rhs : Expr)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        r = @rhs.eval(ctx, env)
        cur = ctx.get(@slot)
        if mask = @mask
          base = cur.swizzle(mask)
          nv = apply_op(base, r)
          ctx.set(@slot, cur.with_swizzle(mask, nv))
          nv
        else
          nv = apply_op(cur, r)
          ctx.set(@slot, nv)
          nv
        end
      end

      private def apply_op(a : Vec4, b : Vec4) : Vec4
        case @op
        when :set then b
        when :add then Vec4.binop(a, b) { |x, y| x + y }
        when :sub then Vec4.binop(a, b) { |x, y| x - y }
        when :mul then Vec4.binop(a, b) { |x, y| x * y }
        when :div then Vec4.binop(a, b) { |x, y| y.abs > 1e-12_f32 ? x / y : 0.0_f32 }
        else           b
        end
      end
    end

    private class VecCtorExpr < Expr
      def initialize(@dim : Int32, @args : Array(Expr))
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        if @args.size == 1
          v = @args[0].eval(ctx, env)
          if v.dim == 1
            return Vec4.new(v.x, v.x, v.x, v.x, @dim)
          else
            return Vec4.new(v.x, v.y, v.z, v.w, @dim)
          end
        end
        comps = StaticArray(Float32, 4).new(0.0_f32)
        idx = 0
        @args.each do |arg|
          break if idx >= @dim
          v = arg.eval(ctx, env)
          v.dim.times do |k|
            break if idx >= @dim
            comps[idx] = v.comp(k)
            idx += 1
          end
        end
        Vec4.new(comps[0], comps[1], comps[2], comps[3], @dim)
      end
    end

    private class CallExpr < Expr
      def initialize(@name : String, @args : Array(Expr), @sampler_hint : Symbol = :main)
      end

      def eval(ctx : Context, env : SampleEnv) : Vec4
        case @name
        when "GetPixel", "getpixel", "GetMain", "getmain"
          return Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32) if @args.empty?
          uv = @args[0].eval(ctx, env)
          env.sample_main(uv.x, uv.y)
        when "GetBlur1", "getblur1"
          return Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32) if @args.empty?
          uv = @args[0].eval(ctx, env)
          env.sample_blur(1, uv.x, uv.y)
        when "GetBlur2", "getblur2"
          return Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32) if @args.empty?
          uv = @args[0].eval(ctx, env)
          env.sample_blur(2, uv.x, uv.y)
        when "GetBlur3", "getblur3"
          return Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32) if @args.empty?
          uv = @args[0].eval(ctx, env)
          env.sample_blur(3, uv.x, uv.y)
        when "tex2D", "tex2d"
          return Vec4.v4(0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32) if @args.size < 2
          uv = @args[1].eval(ctx, env)
          case @sampler_hint
          when :blur1
            c = env.sample_blur(1, uv.x, uv.y)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          when :blur2
            c = env.sample_blur(2, uv.x, uv.y)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          when :blur3
            c = env.sample_blur(3, uv.x, uv.y)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          when :noise
            env.sample_noise(uv.x, uv.y)
          when :pw_main
            c = env.sample_main(uv.x, uv.y, point: true)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          when :fc_main
            c = env.sample_main(uv.x, uv.y, clamp_edge: true)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          when :pc_main
            c = env.sample_main(uv.x, uv.y, clamp_edge: true, point: true)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          else
            c = env.sample_main(uv.x, uv.y)
            Vec4.v4(c.x, c.y, c.z, 1.0_f32)
          end
        when "tex3D", "tex3d"
          return Vec4.v4(0.5_f32, 0.5_f32, 0.5_f32, 1.0_f32) if @args.size < 2
          uvw = @args[1].eval(ctx, env)
          env.sample_noise3d(uvw.x, uvw.y, uvw.z)
        when "mul"
          return Vec4.scalar(0.0_f32) if @args.size < 2
          a = @args[0].eval(ctx, env)
          b = @args[1].eval(ctx, env)
          if a.dim == 4 && b.dim == 2
            # HLSL row-major float2x2 * float2: [x y; z w] * [bx; by]
            Vec4.v2(a.x * b.x + a.y * b.y, a.z * b.x + a.w * b.y)
          elsif a.dim == 2 && b.dim == 4
            # HLSL float2 * row-major float2x2: [ax ay] * [x y; z w]
            Vec4.v2(a.x * b.x + a.y * b.z, a.x * b.y + a.y * b.w)
          else
            Vec4.binop(a, b) { |x, y| x * y }
          end
        when "lum"
          return Vec4.scalar(0.0_f32) if @args.empty?
          c = @args[0].eval(ctx, env)
          Vec4.scalar(c.x * 0.299_f32 + c.y * 0.587_f32 + c.z * 0.114_f32)
        when "ddx", "ddy", "dFdx", "dFdy"
          Vec4.scalar(0.0_f32)
        when "sin"
          unary_f(ctx, env) { |x| Math.sin(x) }
        when "cos"
          unary_f(ctx, env) { |x| Math.cos(x) }
        when "tan"
          unary_f(ctx, env) { |x| Math.tan(x) }
        when "asin"
          unary_f(ctx, env) { |x| Math.asin(x.clamp(-1.0_f32, 1.0_f32)) }
        when "acos"
          unary_f(ctx, env) { |x| Math.acos(x.clamp(-1.0_f32, 1.0_f32)) }
        when "atan"
          unary_f(ctx, env) { |x| Math.atan(x) }
        when "atan2"
          binary_f(ctx, env) { |y, x| Math.atan2(y, x) }
        when "sinh"
          unary_f(ctx, env) { |x| Math.sinh(x.clamp(-10.0_f32, 10.0_f32)) }
        when "cosh"
          unary_f(ctx, env) { |x| Math.cosh(x.clamp(-10.0_f32, 10.0_f32)) }
        when "tanh"
          unary_f(ctx, env) { |x| Math.tanh(x) }
        when "abs"
          unary_f(ctx, env) { |x| x.abs }
        when "sqrt"
          unary_f(ctx, env) { |x| Math.sqrt(Math.max(x, 0.0_f32)) }
        when "rsqrt"
          unary_f(ctx, env) { |x| s = Math.sqrt(Math.max(x, 1e-8_f32)); 1.0_f32 / s }
        when "rcp"
          unary_f(ctx, env) { |x| x.abs > 1e-8_f32 ? 1.0_f32 / x : 0.0_f32 }
        when "pow"
          binary_f(ctx, env) { |a, b| a >= 0.0_f32 ? (a ** b) : -(a.abs ** b) }
        when "exp"
          unary_f(ctx, env) { |x| Math.exp(x.clamp(-20.0_f32, 20.0_f32)) }
        when "exp2"
          unary_f(ctx, env) { |x| 2.0_f32 ** x.clamp(-20.0_f32, 20.0_f32) }
        when "log"
          unary_f(ctx, env) { |x| Math.log(Math.max(x, 1e-8_f32)) }
        when "log2"
          unary_f(ctx, env) { |x| Math.log2(Math.max(x, 1e-8_f32)) }
        when "log10"
          unary_f(ctx, env) { |x| Math.log10(Math.max(x, 1e-8_f32)) }
        when "floor"
          unary_f(ctx, env) { |x| x.floor }
        when "ceil"
          unary_f(ctx, env) { |x| x.ceil }
        when "round"
          unary_f(ctx, env) { |x| x.round }
        when "frac", "fract"
          unary_f(ctx, env) { |x| x - x.floor }
        when "fmod"
          binary_f(ctx, env) { |a, b| b.abs > 1e-12_f32 ? (a - (a / b).trunc * b) : 0.0_f32 }
        when "sign"
          unary_f(ctx, env) { |x| x > 0.0_f32 ? 1.0_f32 : (x < 0.0_f32 ? -1.0_f32 : 0.0_f32) }
        when "saturate"
          unary_f(ctx, env) { |x| x.clamp(0.0_f32, 1.0_f32) }
        when "radians"
          unary_f(ctx, env) { |x| x * (Math::PI / 180.0).to_f32 }
        when "degrees"
          unary_f(ctx, env) { |x| x * (180.0 / Math::PI).to_f32 }
        when "min"
          binary_f(ctx, env) { |a, b| a < b ? a : b }
        when "max"
          binary_f(ctx, env) { |a, b| a > b ? a : b }
        when "clamp"
          return Vec4.scalar(0.0_f32) if @args.size < 3
          v = @args[0].eval(ctx, env)
          lo = @args[1].eval(ctx, env)
          hi = @args[2].eval(ctx, env)
          Vec4.binop(Vec4.binop(v, lo) { |a, b| a > b ? a : b }, hi) { |a, b| a < b ? a : b }
        when "lerp", "mix"
          return Vec4.scalar(0.0_f32) if @args.size < 3
          a = @args[0].eval(ctx, env)
          b = @args[1].eval(ctx, env)
          t = @args[2].eval(ctx, env)
          diff = Vec4.binop(b, a) { |x, y| x - y }
          scaled = Vec4.binop(diff, t) { |x, y| x * y }
          Vec4.binop(a, scaled) { |x, y| x + y }
        when "mad"
          return Vec4.scalar(0.0_f32) if @args.size < 3
          a = @args[0].eval(ctx, env)
          b = @args[1].eval(ctx, env)
          c = @args[2].eval(ctx, env)
          Vec4.binop(Vec4.binop(a, b) { |x, y| x * y }, c) { |x, y| x + y }
        when "step"
          binary_f(ctx, env) { |edge, x| x >= edge ? 1.0_f32 : 0.0_f32 }
        when "smoothstep"
          return Vec4.scalar(0.0_f32) if @args.size < 3
          e0 = @args[0].eval(ctx, env)
          e1 = @args[1].eval(ctx, env)
          x = @args[2].eval(ctx, env)
          denom = Vec4.binop(e1, e0) { |a, b| d = a - b; d.abs > 1e-8_f32 ? d : 1.0_f32 }
          t = Vec4.binop(Vec4.binop(x, e0) { |a, b| a - b }, denom) { |a, b| (a / b).clamp(0.0_f32, 1.0_f32) }
          t.map { |v| v * v * (3.0_f32 - 2.0_f32 * v) }
        when "dot"
          return Vec4.scalar(0.0_f32) if @args.size < 2
          a = @args[0].eval(ctx, env)
          b = @args[1].eval(ctx, env)
          d = Math.min(a.dim, b.dim)
          sum = 0.0_f32
          d.times { |i| sum += a.comp(i) * b.comp(i) }
          Vec4.scalar(sum)
        when "length"
          return Vec4.scalar(0.0_f32) if @args.empty?
          a = @args[0].eval(ctx, env)
          sum = 0.0_f32
          a.dim.times { |i| sum += a.comp(i) * a.comp(i) }
          Vec4.scalar(Math.sqrt(sum))
        when "distance"
          return Vec4.scalar(0.0_f32) if @args.size < 2
          diff = Vec4.binop(@args[0].eval(ctx, env), @args[1].eval(ctx, env)) { |a, b| a - b }
          sum = 0.0_f32
          diff.dim.times { |i| sum += diff.comp(i) * diff.comp(i) }
          Vec4.scalar(Math.sqrt(sum))
        when "normalize"
          return Vec4.scalar(0.0_f32) if @args.empty?
          a = @args[0].eval(ctx, env)
          sum = 0.0_f32
          a.dim.times { |i| sum += a.comp(i) * a.comp(i) }
          len = Math.sqrt(sum)
          len > 1e-8_f32 ? a.map { |x| x / len } : a
        when "cross"
          return Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32) if @args.size < 2
          a = @args[0].eval(ctx, env)
          b = @args[1].eval(ctx, env)
          Vec4.v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        when "reflect"
          return Vec4.scalar(0.0_f32) if @args.size < 2
          i_vec = @args[0].eval(ctx, env)
          n_vec = @args[1].eval(ctx, env)
          d = Math.min(i_vec.dim, n_vec.dim)
          dot_val = 0.0_f32
          d.times { |k| dot_val += i_vec.comp(k) * n_vec.comp(k) }
          scaled = n_vec.map { |x| 2.0_f32 * dot_val * x }
          Vec4.binop(i_vec, scaled) { |a, b| a - b }
        else
          if helper = ctx.helpers[@name]?
            saved = helper.param_slots.map { |s| ctx.get(s) }
            arg_vals = @args.map(&.eval(ctx, env))
            helper.param_slots.each_with_index do |slot, i|
              ctx.set(slot, i < arg_vals.size ? arg_vals[i] : Vec4.scalar(0.0_f32))
            end
            prev_ret = ctx.returned?
            prev_val = ctx.return_val
            ctx.returned = false
            ctx.return_val = Vec4.scalar(0.0_f32)
            helper.body.exec(ctx, env)
            res = ctx.return_val
            ctx.returned = prev_ret
            ctx.return_val = prev_val
            helper.param_slots.each_with_index { |slot, i| ctx.set(slot, saved[i]) }
            res
          else
            @args.empty? ? Vec4.scalar(0.0_f32) : @args[0].eval(ctx, env)
          end
        end
      end

      private def unary_f(ctx : Context, env : SampleEnv, & : Float32 -> Float32) : Vec4
        return Vec4.scalar(0.0_f32) if @args.empty?
        @args[0].eval(ctx, env).map { |x| yield x }
      end

      private def binary_f(ctx : Context, env : SampleEnv, & : Float32, Float32 -> Float32) : Vec4
        return Vec4.scalar(0.0_f32) if @args.size < 2
        Vec4.binop(@args[0].eval(ctx, env), @args[1].eval(ctx, env)) { |a, b| yield(a, b) }
      end
    end

    private class ExprStmt < Stmt
      def initialize(@expr : Expr)
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        @expr.eval(ctx, env)
      end
    end

    private class ReturnStmt < Stmt
      def initialize(@expr : Expr?)
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        ctx.return_val = @expr.try(&.eval(ctx, env)) || Vec4.scalar(0.0_f32)
        ctx.returned = true
      end
    end

    private class BlockStmt < Stmt
      def initialize(@stmts : Array(Stmt))
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        @stmts.each do |s|
          break if ctx.returned?
          s.exec(ctx, env)
        end
      end
    end

    private class IfStmt < Stmt
      def initialize(@cond : Expr, @then_s : Stmt, @else_s : Stmt?)
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        if @cond.eval(ctx, env).truthy?
          @then_s.exec(ctx, env)
        elsif es = @else_s
          es.exec(ctx, env)
        end
      end
    end

    private class ForStmt < Stmt
      def initialize(@init : Stmt?, @cond : Expr?, @step : Expr?, @body : Stmt)
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        @init.try(&.exec(ctx, env))
        guard = 0
        while guard < 64 && !ctx.returned?
          if c = @cond
            break unless c.eval(ctx, env).truthy?
          end
          @body.exec(ctx, env)
          break if ctx.returned?
          @step.try(&.eval(ctx, env))
          guard += 1
        end
      end
    end

    # Compiled MilkDrop HLSL shader program ready for per-pixel execution.
    class Program
      getter stmts : Array(Stmt)
      getter ctx : Context
      getter? uses_blur1 : Bool
      getter? uses_blur2 : Bool
      getter? uses_blur3 : Bool
      getter? uses_noise : Bool

      # Pre-resolved standard uniform slots
      getter s_uv : Int32
      getter s_uv_orig : Int32
      getter s_rad : Int32
      getter s_ang : Int32
      getter s_ret : Int32
      getter s_time : Int32
      getter s_frame : Int32
      getter s_fps : Int32
      getter s_progress : Int32
      getter s_bass : Int32
      getter s_mid : Int32
      getter s_treb : Int32
      getter s_bass_att : Int32
      getter s_mid_att : Int32
      getter s_treb_att : Int32
      getter s_aspect : Int32
      getter s_texsize : Int32
      getter s_texsize_noise_lq : Int32
      getter s_texsize_noise_mq : Int32
      getter s_texsize_noise_hq : Int32
      getter s_texsize_noisevol_lq : Int32
      getter s_texsize_noisevol_hq : Int32
      getter s_roam_cos : Int32
      getter s_roam_sin : Int32
      getter s_slow_roam_cos : Int32
      getter s_slow_roam_sin : Int32
      getter s_hue_shader : Int32
      getter s_rand_frame : Int32
      getter s_rand_preset : Int32
      getter s_blur1_min : Int32
      getter s_blur1_max : Int32
      getter s_blur2_min : Int32
      getter s_blur2_max : Int32
      getter s_blur3_min : Int32
      getter s_blur3_max : Int32
      getter q_slots : Slice(Int32)

      def initialize(
        @stmts : Array(Stmt),
        @ctx : Context,
        @uses_blur1 : Bool,
        @uses_blur2 : Bool,
        @uses_blur3 : Bool,
        @uses_noise : Bool = false,
      )
        @s_uv = @ctx.slot("uv")
        @s_uv_orig = @ctx.slot("uv_orig")
        @s_rad = @ctx.slot("rad")
        @s_ang = @ctx.slot("ang")
        @s_ret = @ctx.slot("ret")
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
        @s_aspect = @ctx.slot("aspect")
        @s_texsize = @ctx.slot("texsize")
        @s_texsize_noise_lq = @ctx.slot("texsize_noise_lq")
        @s_texsize_noise_mq = @ctx.slot("texsize_noise_mq")
        @s_texsize_noise_hq = @ctx.slot("texsize_noise_hq")
        @s_texsize_noisevol_lq = @ctx.slot("texsize_noisevol_lq")
        @s_texsize_noisevol_hq = @ctx.slot("texsize_noisevol_hq")
        @s_roam_cos = @ctx.slot("roam_cos")
        @s_roam_sin = @ctx.slot("roam_sin")
        @s_slow_roam_cos = @ctx.slot("slow_roam_cos")
        @s_slow_roam_sin = @ctx.slot("slow_roam_sin")
        @s_hue_shader = @ctx.slot("hue_shader")
        @s_rand_frame = @ctx.slot("rand_frame")
        @s_rand_preset = @ctx.slot("rand_preset")
        @s_blur1_min = @ctx.slot("blur1_min")
        @s_blur1_max = @ctx.slot("blur1_max")
        @s_blur2_min = @ctx.slot("blur2_min")
        @s_blur2_max = @ctx.slot("blur2_max")
        @s_blur3_min = @ctx.slot("blur3_min")
        @s_blur3_max = @ctx.slot("blur3_max")
        @q_slots = Slice(Int32).new(32) { |i| @ctx.slot("q#{i + 1}") }

        # Seed constant noise texsize & blur range defaults
        ns = NOISE_SIZE.to_f32
        ns_v = Vec4.v4(ns, ns, 1.0_f32 / ns, 1.0_f32 / ns)
        vol_v = Vec4.v4(32.0_f32, 32.0_f32, 1.0_f32 / 32.0_f32, 1.0_f32 / 32.0_f32)
        @ctx.set(@s_texsize_noise_lq, ns_v)
        @ctx.set(@s_texsize_noise_mq, ns_v)
        @ctx.set(@s_texsize_noise_hq, ns_v)
        @ctx.set(@s_texsize_noisevol_lq, vol_v)
        @ctx.set(@s_texsize_noisevol_hq, vol_v)
        @ctx.set(@s_blur1_min, Vec4.scalar(0.0_f32))
        @ctx.set(@s_blur1_max, Vec4.scalar(1.0_f32))
        @ctx.set(@s_blur2_min, Vec4.scalar(0.0_f32))
        @ctx.set(@s_blur2_max, Vec4.scalar(1.0_f32))
        @ctx.set(@s_blur3_min, Vec4.scalar(0.0_f32))
        @ctx.set(@s_blur3_max, Vec4.scalar(1.0_f32))
      end

      def empty? : Bool
        @stmts.empty?
      end

      @[AlwaysInline]
      def eval_pixel(
        env : SampleEnv,
        u : Float32,
        v : Float32,
        u_orig : Float32,
        v_orig : Float32,
        rad : Float32,
        ang : Float32,
      ) : Vec4
        @ctx.returned = false
        @ctx.set(@s_uv, Vec4.v2(u, v))
        @ctx.set(@s_uv_orig, Vec4.v2(u_orig, v_orig))
        @ctx.set(@s_rad, Vec4.scalar(rad))
        @ctx.set(@s_ang, Vec4.scalar(ang))
        @ctx.set(@s_ret, Vec4.v3(0.0_f32, 0.0_f32, 0.0_f32))
        @stmts.each(&.exec(@ctx, env))
        @ctx.get(@s_ret)
      end
    end

    # Lexer + Recursive-Descent Parser for MilkDrop 2 HLSL shader bodies.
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

    private class Parser
      @tokens : Array(Token)
      @pos : Int32 = 0
      @ctx : Context
      getter? uses_blur1 : Bool = false
      getter? uses_blur2 : Bool = false
      getter? uses_blur3 : Bool = false
      getter? uses_noise : Bool = false

      TYPES = Set{
        "float", "float1", "float2", "float3", "float4", "float2x2", "float3x3",
        "half", "half1", "half2", "half3", "half4",
        "int", "int1", "int2", "int3", "int4",
        "uint", "uint2", "uint3", "uint4",
        "bool", "void",
      }

      def initialize(source : String, @ctx : Context)
        @tokens = tokenize(Shader.preprocess(source))
      end

      def parse_program : Array(Stmt)
        stmts = [] of Stmt
        # Parse optional header declarations (helper functions, global constants, sampler decls)
        # before `shader_body { ... }`.
        if idx = @tokens.index { |t| t.kind == TokKind::Ident && t.text == "shader_body" }
          while @pos < idx
            before = @pos
            if peek.kind == TokKind::Ident && peek.text.in?({"sampler", "sampler2D", "sampler3D"})
              # Skip `sampler foo;`
              @pos += 1
              while @pos < idx && peek.kind != TokKind::Semi
                @pos += 1
              end
              match(TokKind::Semi)
            elsif peek.kind == TokKind::Ident && peek.text.in?({"static", "const"})
              @pos += 1
            elsif peek.kind == TokKind::Ident && TYPES.includes?(peek.text) &&
                  peek(1).kind == TokKind::Ident && peek(2).kind == TokKind::LParen
              parse_helper_func
            elsif peek.kind == TokKind::Ident && TYPES.includes?(peek.text)
              if s = parse_decl_stmt
                stmts << s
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
        _ret_type = advance.text
        name = advance.text
        match(TokKind::LParen)
        param_slots = [] of Int32
        while peek.kind != TokKind::RParen && peek.kind != TokKind::Eof
          # Optional qualifiers (in, out, inout, const)
          while peek.kind == TokKind::Ident && peek.text.in?({"in", "out", "inout", "const"})
            @pos += 1
          end
          # Param type
          @pos += 1 if peek.kind == TokKind::Ident && TYPES.includes?(peek.text)
          if peek.kind == TokKind::Ident
            param_slots << @ctx.slot(advance.text)
          end
          break unless match(TokKind::Comma)
        end
        match(TokKind::RParen)
        if peek.kind == TokKind::LBrace
          body = parse_stmt || BlockStmt.new([] of Stmt)
          @ctx.helpers[name] = HelperFunc.new(param_slots, body)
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

      private def parse_stmt : Stmt?
        case peek.kind
        when TokKind::Semi, TokKind::Comma
          @pos += 1
          return nil
        when TokKind::LBrace
          @pos += 1
          list = [] of Stmt
          while peek.kind != TokKind::RBrace && peek.kind != TokKind::Eof
            before = @pos
            if s = parse_stmt
              list << s
            end
            @pos += 1 if @pos == before
          end
          match(TokKind::RBrace)
          return BlockStmt.new(list)
        when TokKind::Ident
          case peek.text
          when "if"
            @pos += 1
            match(TokKind::LParen)
            cond = parse_expr
            match(TokKind::RParen)
            then_s = parse_stmt || BlockStmt.new([] of Stmt)
            else_s = nil.as(Stmt?)
            if peek.kind == TokKind::Ident && peek.text == "else"
              @pos += 1
              else_s = parse_stmt
            end
            return IfStmt.new(cond, then_s, else_s)
          when "for"
            @pos += 1
            match(TokKind::LParen)
            init = peek.kind == TokKind::Semi ? nil : parse_stmt
            match(TokKind::Semi) if init.nil?
            cond = peek.kind == TokKind::Semi ? nil : parse_expr
            match(TokKind::Semi)
            step = peek.kind == TokKind::RParen ? nil : parse_expr
            match(TokKind::RParen)
            body = parse_stmt || BlockStmt.new([] of Stmt)
            return ForStmt.new(init, cond, step, body)
          when "return"
            @pos += 1
            if peek.kind == TokKind::Semi
              @pos += 1
              return ReturnStmt.new(nil)
            end
            expr = parse_expr
            match(TokKind::Semi)
            return ReturnStmt.new(expr)
          when "const", "static"
            @pos += 1
            return parse_stmt
          when .in?(TYPES)
            return parse_decl_stmt
          end
        end

        expr = parse_expr
        match(TokKind::Semi) || match(TokKind::Comma)
        ExprStmt.new(expr)
      end

      private def parse_decl_stmt : Stmt
        type_name = advance.text
        dim = case type_name
              when "float2", "half2", "int2", "uint2"             then 2
              when "float3", "half3", "int3", "uint3"             then 3
              when "float4", "half4", "int4", "uint4", "float2x2" then 4
              else                                                     1
              end

        stmts = [] of Stmt
        loop do
          break unless peek.kind == TokKind::Ident
          name = advance.text
          slot = @ctx.slot(name)
          if match(TokKind::Assign)
            rhs = parse_expr
            val_expr = dim > 1 ? VecCtorExpr.new(dim, [rhs]) : rhs
            stmts << ExprStmt.new(AssignExpr.new(slot, nil, :set, val_expr))
          else
            stmts << ExprStmt.new(AssignExpr.new(slot, nil, :set, LitExpr.new(Vec4.new(0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, dim))))
          end
          break unless match(TokKind::Comma)
        end
        match(TokKind::Semi)
        stmts.size == 1 ? stmts[0] : BlockStmt.new(stmts)
      end

      private def parse_expr : Expr
        parse_assign
      end

      private def parse_assign : Expr
        # Check for `ident [.swizzle] (= | += | -= | *= | /=) expr`
        if peek.kind == TokKind::Ident
          save = @pos
          name = advance.text
          mask = nil.as(Slice(Int32)?)
          if match(TokKind::Dot) && peek.kind == TokKind::Ident
            mask = parse_swizzle_mask(advance.text)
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
            return AssignExpr.new(@ctx.slot(name), mask, op, rhs)
          end
          @pos = save
        end
        parse_ternary
      end

      private def parse_ternary : Expr
        expr = parse_or
        if match(TokKind::Question)
          then_e = parse_expr
          match(TokKind::Colon)
          else_e = parse_ternary
          return TernaryExpr.new(expr, then_e, else_e)
        end
        expr
      end

      private def parse_or : Expr
        expr = parse_and
        while match(TokKind::Or)
          expr = BinExpr.new(:or, expr, parse_and)
        end
        expr
      end

      private def parse_and : Expr
        expr = parse_equality
        while match(TokKind::And)
          expr = BinExpr.new(:and, expr, parse_equality)
        end
        expr
      end

      private def parse_equality : Expr
        expr = parse_comparison
        loop do
          if match(TokKind::Eq)
            expr = BinExpr.new(:eq, expr, parse_comparison)
          elsif match(TokKind::Ne)
            expr = BinExpr.new(:ne, expr, parse_comparison)
          else
            break
          end
        end
        expr
      end

      private def parse_comparison : Expr
        expr = parse_term
        loop do
          if match(TokKind::Lt)
            expr = BinExpr.new(:lt, expr, parse_term)
          elsif match(TokKind::Le)
            expr = BinExpr.new(:le, expr, parse_term)
          elsif match(TokKind::Gt)
            expr = BinExpr.new(:gt, expr, parse_term)
          elsif match(TokKind::Ge)
            expr = BinExpr.new(:ge, expr, parse_term)
          else
            break
          end
        end
        expr
      end

      private def parse_term : Expr
        expr = parse_factor
        loop do
          if match(TokKind::Plus)
            expr = BinExpr.new(:add, expr, parse_factor)
          elsif match(TokKind::Minus)
            expr = BinExpr.new(:sub, expr, parse_factor)
          else
            break
          end
        end
        expr
      end

      private def parse_factor : Expr
        expr = parse_unary
        loop do
          if match(TokKind::Star)
            expr = BinExpr.new(:mul, expr, parse_unary)
          elsif match(TokKind::Slash)
            expr = BinExpr.new(:div, expr, parse_unary)
          elsif match(TokKind::Percent)
            expr = BinExpr.new(:mod, expr, parse_unary)
          else
            break
          end
        end
        expr
      end

      private def parse_unary : Expr
        if match(TokKind::Minus)
          UnaryExpr.new(:neg, parse_unary)
        elsif match(TokKind::Plus)
          parse_unary
        elsif match(TokKind::Bang)
          UnaryExpr.new(:not, parse_unary)
        else
          parse_postfix
        end
      end

      private def parse_postfix : Expr
        expr = parse_primary
        loop do
          if match(TokKind::Dot)
            if peek.kind == TokKind::Ident
              swiz = advance.text
              if mask = parse_swizzle_mask(swiz)
                expr = SwizzleExpr.new(expr, mask)
              end
            end
          elsif match(TokKind::LBracket)
            idx_e = parse_expr
            match(TokKind::RBracket)
            expr = IndexExpr.new(expr, idx_e)
          else
            break
          end
        end
        expr
      end

      private def parse_primary : Expr
        t = peek
        case t.kind
        when TokKind::Num
          @pos += 1
          val = t.text.rstrip("fFhHuU").to_f32? || 0.0_f32
          LitExpr.new(Vec4.scalar(val))
        when TokKind::LParen
          @pos += 1
          # Handle C/HLSL style casts like `(float3)expr`
          if peek.kind == TokKind::Ident && TYPES.includes?(peek.text) && peek(1).kind == TokKind::RParen
            type_name = advance.text
            @pos += 1 # skip ')'
            inner = parse_unary
            dim = case type_name
                  when "float2", "half2", "int2", "uint2"             then 2
                  when "float3", "half3", "int3", "uint3"             then 3
                  when "float4", "half4", "int4", "uint4", "float2x2" then 4
                  else                                                     1
                  end
            return dim > 1 ? VecCtorExpr.new(dim, [inner]) : inner
          end
          expr = parse_expr
          match(TokKind::RParen)
          expr
        when TokKind::Ident
          @pos += 1
          name = t.text
          if match(TokKind::LParen)
            sampler_hint = :main
            args = [] of Expr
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
                  elsif sname.includes?("fc_main")
                    sampler_hint = :fc_main
                  elsif sname.includes?("pc_main")
                    sampler_hint = :pc_main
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

            case name
            when "float", "float1", "half", "half1", "int", "int1", "uint"
              return args.empty? ? LitExpr.new(Vec4.scalar(0.0_f32)) : args[0]
            when "float2", "half2", "int2", "uint2"
              return VecCtorExpr.new(2, args)
            when "float3", "half3", "int3", "uint3"
              return VecCtorExpr.new(3, args)
            when "float4", "half4", "int4", "uint4", "float2x2"
              return VecCtorExpr.new(4, args)
            else
              return CallExpr.new(name, args, sampler_hint)
            end
          else
            case name
            when "true"  then LitExpr.new(Vec4.scalar(1.0_f32))
            when "false" then LitExpr.new(Vec4.scalar(0.0_f32))
            when "M_PI", "pi", "PI"
              LitExpr.new(Vec4.scalar(Math::PI.to_f32))
            when "M_PI_2"
              LitExpr.new(Vec4.scalar((Math::PI * 0.5).to_f32))
            when "M_INV_PI_2"
              LitExpr.new(Vec4.scalar((2.0 / Math::PI).to_f32))
            else
              VarExpr.new(@ctx.slot(name))
            end
          end
        else
          LitExpr.new(Vec4.scalar(0.0_f32))
        end
      end

      private def parse_swizzle_mask(s : String) : Slice(Int32)?
        return if s.empty? || s.size > 4
        mask = Slice(Int32).new(s.size, 0)
        s.each_char_with_index do |c, i|
          idx = case c
                when 'x', 'r' then 0
                when 'y', 'g' then 1
                when 'z', 'b' then 2
                when 'w', 'a' then 3
                else               return nil
                end
          mask[i] = idx
        end
        mask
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
          # Number literal (including .5)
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
          # Identifier
          if c.ascii_letter? || c == '_'
            start = i
            i += 1
            while i < n && (src[i].ascii_alphanumeric? || src[i] == '_')
              i += 1
            end
            tokens << Token.new(TokKind::Ident, src[start...i])
            next
          end
          # Two-char operators
          if i + 1 < n
            two = src[i, 2]
            tok = case two
                  when "+=" then TokKind::PlusEq
                  when "-=" then TokKind::MinusEq
                  when "*=" then TokKind::StarEq
                  when "/=" then TokKind::SlashEq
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
          # Single-char tokens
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
    end

    def self.compile(source : String) : Program
      ctx = Context.new
      return Program.new([] of Stmt, ctx, false, false, false, false) if source.blank?

      parser = Parser.new(source, ctx)
      stmts = parser.parse_program
      Program.new(stmts, ctx, parser.uses_blur1?, parser.uses_blur2?, parser.uses_blur3?, parser.uses_noise?)
    end
  end
end
