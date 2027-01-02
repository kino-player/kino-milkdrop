module Milkdrop
  # Pure-Crystal HLSL subset compiler and per-pixel evaluator for MilkDrop 2
  # `warp_` and `comp_` shaders.
  #
  # Supports `shader_body { ... }`, `float`/`float2`/`float3`/`float4` declarations
  # and constructors, component swizzles (read and write), arithmetic/comparison/
  # ternary operators, `if`/`else`/`for`, `GetPixel`, `GetBlur1`/`2`/`3`, `tex2D`,
  # `lum`, and standard HLSL math functions (`sin`, `cos`, `lerp`, `saturate`,
  # `clamp`, `pow`, `length`, `dot`, `normalize`, `smoothstep`, etc.).
  module Shader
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
        dim = a.dim >= b.dim ? a.dim : b.dim
        if dim == 1
          Vec4.scalar(yield(a.x, b.x))
        else
          ax, ay, az, aw = a.dim == 1 ? {a.x, a.x, a.x, a.x} : {a.x, a.y, a.z, a.w}
          bx, by, bz, bw = b.dim == 1 ? {b.x, b.x, b.x, b.x} : {b.x, b.y, b.z, b.w}
          Vec4.new(yield(ax, bx), yield(ay, by), yield(az, bz), yield(aw, bw), dim)
        end
      end
    end

    # Holds the source framebuffer and lazily computed blur mip levels for shader sampling.
    class SampleEnv
      getter width : Int32
      getter height : Int32
      getter main : Bytes
      property wrap : Bool
      @blur1 : Bytes? = nil
      @blur2 : Bytes? = nil
      @blur3 : Bytes? = nil

      def initialize(@main : Bytes, @width : Int32, @height : Int32, @wrap : Bool = true)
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
      def sample(buf : Bytes, u : Float32, v : Float32, *, clamp_edge : Bool = false) : Vec4
        su = u.finite? ? u : 0.0_f32
        sv = v.finite? ? v : 0.0_f32
        if @wrap && !clamp_edge
          su = su - su.floor
          sv = sv - sv.floor
        else
          su = su.clamp(0.0_f32, 1.0_f32)
          sv = sv.clamp(0.0_f32, 1.0_f32)
        end

        w = @width
        h = @height
        fx = su * (w - 1).to_f32
        fy = sv * (h - 1).to_f32
        ix = fx.to_i.clamp(0, {w - 2, 0}.max)
        iy = fy.to_i.clamp(0, {h - 2, 0}.max)
        tx = fx - ix
        ty = fy - iy

        ptr = buf.to_unsafe
        i00 = (iy * w + ix) * 4
        i10 = w > 1 ? i00 + 4 : i00
        i01 = h > 1 ? i00 + w * 4 : i00
        i11 = (w > 1 && h > 1) ? i01 + 4 : i01

        w00 = (1.0_f32 - tx) * (1.0_f32 - ty)
        w10 = tx * (1.0_f32 - ty)
        w01 = (1.0_f32 - tx) * ty
        w11 = tx * ty

        inv255 = 1.0_f32 / 255.0_f32
        r = (ptr[i00] * w00 + ptr[i10] * w10 + ptr[i01] * w01 + ptr[i11] * w11) * inv255
        g = (ptr[i00 + 1] * w00 + ptr[i10 + 1] * w10 + ptr[i01 + 1] * w01 + ptr[i11 + 1] * w11) * inv255
        b = (ptr[i00 + 2] * w00 + ptr[i10 + 2] * w10 + ptr[i01 + 2] * w01 + ptr[i11 + 2] * w11) * inv255
        Vec4.v3(r, g, b)
      end

      @[AlwaysInline]
      def sample_main(u : Float32, v : Float32) : Vec4
        sample(@main, u, v)
      end

      @[AlwaysInline]
      def sample_blur(level : Int32, u : Float32, v : Float32) : Vec4
        buf = case level
              when 1 then @blur1 || @main
              when 2 then @blur2 || @blur1 || @main
              else        @blur3 || @blur2 || @blur1 || @main
              end
        sample(buf, u, v, clamp_edge: true)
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

    # Slot-indexed runtime context for zero-hash-lookup per-pixel shader evaluation.
    class Context
      getter values : Array(Vec4)
      @names : Hash(String, Int32)

      def initialize
        @values = [] of Vec4
        @names = {} of String => Int32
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
        when "GetPixel", "getpixel"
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
          c = case @sampler_hint
              when :blur1 then env.sample_blur(1, uv.x, uv.y)
              when :blur2 then env.sample_blur(2, uv.x, uv.y)
              when :blur3 then env.sample_blur(3, uv.x, uv.y)
              else             env.sample_main(uv.x, uv.y)
              end
          Vec4.v4(c.x, c.y, c.z, 1.0_f32)
        when "lum"
          return Vec4.scalar(0.0_f32) if @args.empty?
          c = @args[0].eval(ctx, env)
          Vec4.scalar(c.x * 0.299_f32 + c.y * 0.587_f32 + c.z * 0.114_f32)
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
        when "abs"
          unary_f(ctx, env) { |x| x.abs }
        when "sqrt"
          unary_f(ctx, env) { |x| Math.sqrt(Math.max(x, 0.0_f32)) }
        when "rsqrt"
          unary_f(ctx, env) { |x| s = Math.sqrt(Math.max(x, 1e-8_f32)); 1.0_f32 / s }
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
        else
          @args.empty? ? Vec4.scalar(0.0_f32) : @args[0].eval(ctx, env)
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

    private class BlockStmt < Stmt
      def initialize(@stmts : Array(Stmt))
      end

      def exec(ctx : Context, env : SampleEnv) : Nil
        @stmts.each(&.exec(ctx, env))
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
        while guard < 64
          if c = @cond
            break unless c.eval(ctx, env).truthy?
          end
          @body.exec(ctx, env)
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
      getter s_roam_cos : Int32
      getter s_roam_sin : Int32
      getter s_slow_roam_cos : Int32
      getter s_slow_roam_sin : Int32
      getter s_hue_shader : Int32
      getter q_slots : Slice(Int32)

      def initialize(
        @stmts : Array(Stmt),
        @ctx : Context,
        @uses_blur1 : Bool,
        @uses_blur2 : Bool,
        @uses_blur3 : Bool,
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
        @s_roam_cos = @ctx.slot("roam_cos")
        @s_roam_sin = @ctx.slot("roam_sin")
        @s_slow_roam_cos = @ctx.slot("slow_roam_cos")
        @s_slow_roam_sin = @ctx.slot("slow_roam_sin")
        @s_hue_shader = @ctx.slot("hue_shader")
        @q_slots = Slice(Int32).new(32) { |i| @ctx.slot("q#{i + 1}") }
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

      TYPES = Set{"float", "float2", "float3", "float4", "half", "half2", "half3", "half4", "int", "int2", "int3", "int4", "bool"}

      def initialize(source : String, @ctx : Context)
        @tokens = tokenize(source)
      end

      def parse_program : Array(Stmt)
        stmts = [] of Stmt
        # Skip optional header before `shader_body { ... }`
        if idx = @tokens.index { |t| t.kind == TokKind::Ident && t.text == "shader_body" }
          @pos = idx + 1
          if peek.kind == TokKind::LBrace
            @pos += 1
            while peek.kind != TokKind::RBrace && peek.kind != TokKind::Eof
              if s = parse_stmt
                stmts << s
              else
                @pos += 1
              end
            end
            return stmts
          end
        end

        while peek.kind != TokKind::Eof
          if s = parse_stmt
            stmts << s
          else
            @pos += 1
          end
        end
        stmts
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
        when TokKind::Semi
          @pos += 1
          return nil
        when TokKind::LBrace
          @pos += 1
          list = [] of Stmt
          while peek.kind != TokKind::RBrace && peek.kind != TokKind::Eof
            if s = parse_stmt
              list << s
            else
              @pos += 1
            end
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
          when "const", "static"
            @pos += 1
            return parse_stmt
          when .in?(TYPES)
            return parse_decl_stmt
          end
        end

        expr = parse_expr
        match(TokKind::Semi)
        ExprStmt.new(expr)
      end

      private def parse_decl_stmt : Stmt
        type_name = advance.text
        dim = case type_name
              when "float2", "half2", "int2" then 2
              when "float3", "half3", "int3" then 3
              when "float4", "half4", "int4" then 4
              else                                1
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
        while match(TokKind::Dot)
          if peek.kind == TokKind::Ident
            swiz = advance.text
            if mask = parse_swizzle_mask(swiz)
              expr = SwizzleExpr.new(expr, mask)
            end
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
                  when "float2", "half2", "int2" then 2
                  when "float3", "half3", "int3" then 3
                  when "float4", "half4", "int4" then 4
                  else                                1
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
                if (name == "tex2D" || name == "tex2d") && args.empty? && peek.kind == TokKind::Ident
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

            case name
            when "float", "half", "int"    then return args.empty? ? LitExpr.new(Vec4.scalar(0.0_f32)) : args[0]
            when "float2", "half2", "int2" then return VecCtorExpr.new(2, args)
            when "float3", "half3", "int3" then return VecCtorExpr.new(3, args)
            when "float4", "half4", "int4" then return VecCtorExpr.new(4, args)
            else                                return CallExpr.new(name, args, sampler_hint)
            end
          else
            case name
            when "true"  then LitExpr.new(Vec4.scalar(1.0_f32))
            when "false" then LitExpr.new(Vec4.scalar(0.0_f32))
            when "M_PI", "pi", "PI"
              LitExpr.new(Vec4.scalar(Math::PI.to_f32))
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
          # Line comment //
          if c == '/' && i + 1 < n && src[i + 1] == '/'
            i += 2
            while i < n && src[i] != '\n'
              i += 1
            end
            next
          end
          # Block comment /* ... */
          if c == '/' && i + 1 < n && src[i + 1] == '*'
            i += 2
            while i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')
              i += 1
            end
            i += 2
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
              elsif ch == 'f' || ch == 'F' || ch == 'h' || ch == 'H'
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
      return Program.new([] of Stmt, ctx, false, false, false) if source.blank?

      parser = Parser.new(source, ctx)
      stmts = parser.parse_program
      Program.new(stmts, ctx, parser.uses_blur1?, parser.uses_blur2?, parser.uses_blur3?)
    end
  end
end
