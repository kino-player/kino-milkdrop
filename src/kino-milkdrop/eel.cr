module Milkdrop
  # Nullsoft EEL2-compatible expression compiler and stack-based bytecode VM
  # for executing MilkDrop `.milk` `per_frame`, `per_pixel`, `wave`, and `shape` equations.
  module EEL
    enum Op : UInt8
      PushConst
      LoadVar
      StoreVar
      Pop
      Neg
      Not
      Add
      Sub
      Mul
      Div
      Mod
      Pow
      Eq
      Neq
      Lt
      Lte
      Gt
      Gte
      And
      Or
      # 1-arg math builtins
      Sin
      Cos
      Tan
      Asin
      Acos
      Atan
      Abs
      Sqrt
      Sqr
      Exp
      Log
      Log10
      Floor
      Ceil
      Int
      Sign
      Bnot
      Rand
      InvSqrt
      # 2-arg math builtins
      Atan2
      Min
      Max
      Equal
      Above
      Below
      Bor
      Band
      BitOr
      BitAnd
      Sigmoid
      # 3-arg builtin
      If
    end

    struct Inst
      getter op : Op
      getter arg : Int32
      getter val : Float64

      def initialize(@op : Op, @arg : Int32 = 0, @val : Float64 = 0.0)
      end
    end

    # Shared variable table mapping case-insensitive EEL2 variable names to
    # dense integer slots in a `Float64` register file.
    class Context
      getter values : Array(Float64)
      @slots = {} of String => Int32
      @rng = Random.new

      def initialize
        @values = [] of Float64
      end

      def slot(name : String) : Int32
        key = name.downcase
        @slots[key] ||= begin
          idx = @values.size
          @values << 0.0
          idx
        end
      end

      def [](name : String) : Float64
        if idx = @slots[name.downcase]?
          @values[idx]
        else
          0.0
        end
      end

      def []=(name : String, value : Float64) : Float64
        @values[slot(name)] = value
      end

      @[AlwaysInline]
      def get(slot : Int32) : Float64
        @values.unsafe_fetch(slot)
      end

      @[AlwaysInline]
      def set(slot : Int32, value : Float64) : Nil
        @values.to_unsafe[slot] = value
      end

      def next_rand(max : Float64) : Float64
        return 0.0 if max <= 0.0 || !max.finite?
        @rng.rand * max
      end

      def reset_all : Nil
        @values.fill(0.0)
      end
    end

    # Compiled bytecode program ready for fast allocation-free execution.
    class Program
      getter code : Array(Inst)
      @stack = Slice(Float64).new(256, 0.0)

      def initialize(@code : Array(Inst))
      end

      def empty? : Bool
        @code.empty?
      end

      def run(ctx : Context) : Float64
        return 0.0 if @code.empty?
        sp = 0
        stack = @stack.to_unsafe
        vals = ctx.values.to_unsafe
        code_ptr = @code.to_unsafe
        len = @code.size
        i = 0

        while i < len
          inst = code_ptr[i]
          case inst.op
          in .push_const?
            stack[sp] = inst.val
            sp += 1
          in .load_var?
            stack[sp] = vals[inst.arg]
            sp += 1
          in .store_var?
            v = stack[sp - 1]
            v = 0.0 unless v.finite?
            vals[inst.arg] = v
          in .pop?
            sp -= 1 if sp > 0
          in .neg?
            stack[sp - 1] = -stack[sp - 1]
          in .not?
            stack[sp - 1] = stack[sp - 1].abs < 1e-9 ? 1.0 : 0.0
          in .add?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] + stack[sp]
          in .sub?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] - stack[sp]
          in .mul?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] * stack[sp]
          in .div?
            sp -= 1
            b = stack[sp]
            stack[sp - 1] = b.abs < 1e-12 ? 0.0 : stack[sp - 1] / b
          in .mod?
            sp -= 1
            b = stack[sp].to_i64
            stack[sp - 1] = b == 0 ? 0.0 : (stack[sp - 1].to_i64 % b).to_f64
          in .pow?
            sp -= 1
            a = stack[sp - 1]
            b = stack[sp]
            r = (a < 0.0 && b != b.trunc) ? 0.0 : a ** b
            stack[sp - 1] = r.finite? ? r : 0.0
          in .eq?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1] - stack[sp]).abs < 1e-6 ? 1.0 : 0.0
          in .neq?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1] - stack[sp]).abs >= 1e-6 ? 1.0 : 0.0
          in .lt?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] < stack[sp] ? 1.0 : 0.0
          in .lte?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] <= stack[sp] ? 1.0 : 0.0
          in .gt?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] > stack[sp] ? 1.0 : 0.0
          in .gte?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] >= stack[sp] ? 1.0 : 0.0
          in .and?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].abs >= 1e-9 && stack[sp].abs >= 1e-9) ? 1.0 : 0.0
          in .or?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].abs >= 1e-9 || stack[sp].abs >= 1e-9) ? 1.0 : 0.0
          in .sin?
            stack[sp - 1] = Math.sin(stack[sp - 1])
          in .cos?
            stack[sp - 1] = Math.cos(stack[sp - 1])
          in .tan?
            r = Math.tan(stack[sp - 1])
            stack[sp - 1] = r.finite? ? r.clamp(-1e6, 1e6) : 0.0
          in .asin?
            stack[sp - 1] = Math.asin(stack[sp - 1].clamp(-1.0, 1.0))
          in .acos?
            stack[sp - 1] = Math.acos(stack[sp - 1].clamp(-1.0, 1.0))
          in .atan?
            stack[sp - 1] = Math.atan(stack[sp - 1])
          in .abs?
            stack[sp - 1] = stack[sp - 1].abs
          in .sqrt?
            v = stack[sp - 1]
            stack[sp - 1] = v > 0.0 ? Math.sqrt(v) : 0.0
          in .sqr?
            v = stack[sp - 1]
            stack[sp - 1] = v * v
          in .exp?
            r = Math.exp(stack[sp - 1].clamp(-80.0, 80.0))
            stack[sp - 1] = r.finite? ? r : 0.0
          in .log?
            v = stack[sp - 1]
            stack[sp - 1] = v > 1e-12 ? Math.log(v) : 0.0
          in .log10?
            v = stack[sp - 1]
            stack[sp - 1] = v > 1e-12 ? Math.log10(v) : 0.0
          in .floor?
            stack[sp - 1] = stack[sp - 1].floor
          in .ceil?
            stack[sp - 1] = stack[sp - 1].ceil
          in .int?
            stack[sp - 1] = stack[sp - 1].trunc
          in .sign?
            v = stack[sp - 1]
            stack[sp - 1] = v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0)
          in .bnot?
            stack[sp - 1] = stack[sp - 1].abs < 1e-9 ? 1.0 : 0.0
          in .rand?
            stack[sp - 1] = ctx.next_rand(stack[sp - 1])
          in .inv_sqrt?
            v = stack[sp - 1]
            stack[sp - 1] = v > 1e-12 ? 1.0 / Math.sqrt(v) : 0.0
          in .atan2?
            sp -= 1
            stack[sp - 1] = Math.atan2(stack[sp - 1], stack[sp])
          in .min?
            sp -= 1
            a = stack[sp - 1]
            b = stack[sp]
            stack[sp - 1] = a < b ? a : b
          in .max?
            sp -= 1
            a = stack[sp - 1]
            b = stack[sp]
            stack[sp - 1] = a > b ? a : b
          in .equal?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1] - stack[sp]).abs < 1e-6 ? 1.0 : 0.0
          in .above?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] > stack[sp] ? 1.0 : 0.0
          in .below?
            sp -= 1
            stack[sp - 1] = stack[sp - 1] < stack[sp] ? 1.0 : 0.0
          in .bor?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].abs >= 1e-9 || stack[sp].abs >= 1e-9) ? 1.0 : 0.0
          in .band?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].abs >= 1e-9 && stack[sp].abs >= 1e-9) ? 1.0 : 0.0
          in .bit_or?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].to_i64 | stack[sp].to_i64).to_f64
          in .bit_and?
            sp -= 1
            stack[sp - 1] = (stack[sp - 1].to_i64 & stack[sp].to_i64).to_f64
          in .sigmoid?
            sp -= 1
            x = stack[sp - 1]
            t = stack[sp]
            stack[sp - 1] = 1.0 / (1.0 + Math.exp((-x * t).clamp(-80.0, 80.0)))
          in .if?
            sp -= 2
            cond = stack[sp - 1]
            t_val = stack[sp]
            f_val = stack[sp + 1]
            stack[sp - 1] = cond.abs >= 1e-9 ? t_val : f_val
          end
          i += 1
        end
        sp > 0 ? stack[sp - 1] : 0.0
      end
    end

    private enum TokKind
      Number
      Ident
      LParen
      RParen
      Comma
      Semi
      Assign
      PlusAssign
      MinusAssign
      MulAssign
      DivAssign
      ModAssign
      Plus
      Minus
      Star
      Slash
      Percent
      Caret
      Bang
      Eq
      Neq
      Lt
      Lte
      Gt
      Gte
      Amp
      Pipe
      Eof
    end

    private record Token, kind : TokKind, text : String = "", num : Float64 = 0.0

    # Compiles EEL2 source code into a `Program` bound to `ctx`'s variable slots.
    def self.compile(source : String, ctx : Context) : Program
      tokens = tokenize(source)
      parser = Parser.new(tokens, ctx)
      Program.new(parser.parse_program)
    end

    private def self.tokenize(source : String) : Array(Token)
      tokens = [] of Token
      bytes = source.to_slice
      len = bytes.size
      i = 0

      while i < len
        b = bytes[i]
        ch = b.chr

        # Whitespace
        if ch.ascii_whitespace?
          i += 1
          next
        end

        # Line comment //
        if ch == '/' && i + 1 < len && bytes[i + 1].chr == '/'
          i += 2
          while i < len && bytes[i].chr != '\n'
            i += 1
          end
          next
        end

        # Block comment /* ... */
        if ch == '/' && i + 1 < len && bytes[i + 1].chr == '*'
          i += 2
          while i + 1 < len && !(bytes[i].chr == '*' && bytes[i + 1].chr == '/')
            i += 1
          end
          i += 2 if i + 1 < len
          next
        end

        # Number literal (including .5, 1e-3, 0xFF)
        if ch.ascii_number? || (ch == '.' && i + 1 < len && bytes[i + 1].chr.ascii_number?)
          start = i
          if ch == '0' && i + 1 < len && (bytes[i + 1].chr == 'x' || bytes[i + 1].chr == 'X')
            i += 2
            while i < len && bytes[i].chr.hex?
              i += 1
            end
            num = String.new(bytes[start + 2, i - start - 2]).to_i64?(16).try(&.to_f64) || 0.0
            tokens << Token.new(TokKind::Number, num: num)
          else
            has_dot = false
            while i < len
              c = bytes[i].chr
              if c.ascii_number?
                i += 1
              elsif c == '.' && !has_dot
                has_dot = true
                i += 1
              elsif (c == 'e' || c == 'E') && i > start
                i += 1
                i += 1 if i < len && (bytes[i].chr == '+' || bytes[i].chr == '-')
              else
                break
              end
            end
            num = String.new(bytes[start, i - start]).to_f64? || 0.0
            tokens << Token.new(TokKind::Number, num: num)
          end
          next
        end

        # Identifier
        if ch.ascii_letter? || ch == '_'
          start = i
          i += 1
          while i < len && (bytes[i].chr.ascii_alphanumeric? || bytes[i].chr == '_' || bytes[i].chr == '.')
            i += 1
          end
          tokens << Token.new(TokKind::Ident, text: String.new(bytes[start, i - start]))
          next
        end

        # Two-char operators
        nxt = i + 1 < len ? bytes[i + 1].chr : '\0'
        case {ch, nxt}
        when {'=', '='} then tokens << Token.new(TokKind::Eq); i += 2; next
        when {'!', '='} then tokens << Token.new(TokKind::Neq); i += 2; next
        when {'<', '='} then tokens << Token.new(TokKind::Lte); i += 2; next
        when {'>', '='} then tokens << Token.new(TokKind::Gte); i += 2; next
        when {'+', '='} then tokens << Token.new(TokKind::PlusAssign); i += 2; next
        when {'-', '='} then tokens << Token.new(TokKind::MinusAssign); i += 2; next
        when {'*', '='} then tokens << Token.new(TokKind::MulAssign); i += 2; next
        when {'/', '='} then tokens << Token.new(TokKind::DivAssign); i += 2; next
        when {'%', '='} then tokens << Token.new(TokKind::ModAssign); i += 2; next
        when {'&', '&'} then tokens << Token.new(TokKind::Amp); i += 2; next
        when {'|', '|'} then tokens << Token.new(TokKind::Pipe); i += 2; next
        end

        # Single-char tokens
        case ch
        when '(' then tokens << Token.new(TokKind::LParen)
        when ')' then tokens << Token.new(TokKind::RParen)
        when ',' then tokens << Token.new(TokKind::Comma)
        when ';' then tokens << Token.new(TokKind::Semi)
        when '=' then tokens << Token.new(TokKind::Assign)
        when '+' then tokens << Token.new(TokKind::Plus)
        when '-' then tokens << Token.new(TokKind::Minus)
        when '*' then tokens << Token.new(TokKind::Star)
        when '/' then tokens << Token.new(TokKind::Slash)
        when '%' then tokens << Token.new(TokKind::Percent)
        when '^' then tokens << Token.new(TokKind::Caret)
        when '!' then tokens << Token.new(TokKind::Bang)
        when '<' then tokens << Token.new(TokKind::Lt)
        when '>' then tokens << Token.new(TokKind::Gt)
        when '&' then tokens << Token.new(TokKind::Amp)
        when '|' then tokens << Token.new(TokKind::Pipe)
        else
          # Skip unknown punctuation gracefully
        end
        i += 1
      end

      tokens << Token.new(TokKind::Eof)
      tokens
    end

    private class Parser
      @pos = 0
      @code = [] of Inst

      def initialize(@tokens : Array(Token), @ctx : Context)
      end

      def parse_program : Array(Inst)
        while !at?(TokKind::Eof)
          if at?(TokKind::Semi)
            advance
            next
          end
          before = @pos
          parse_expr
          @code << Inst.new(Op::Pop)
          if at?(TokKind::Semi)
            advance
          elsif @pos == before
            # Recover from syntax quirk without infinite loop
            advance
          end
        end
        @code
      end

      private def peek(offset : Int32 = 0) : Token
        idx = @pos + offset
        idx < @tokens.size ? @tokens[idx] : @tokens.last
      end

      private def at?(kind : TokKind) : Bool
        peek.kind == kind
      end

      private def advance : Token
        tok = peek
        @pos += 1 if @pos < @tokens.size - 1
        tok
      end

      private def parse_expr : Nil
        parse_assign
      end

      private def parse_assign : Nil
        if at?(TokKind::Ident)
          nxt = peek(1).kind
          if nxt.assign? || nxt.plus_assign? || nxt.minus_assign? || nxt.mul_assign? || nxt.div_assign? || nxt.mod_assign?
            name = advance.text
            op_kind = advance.kind
            slot = @ctx.slot(name)
            if op_kind.assign?
              parse_assign
              @code << Inst.new(Op::StoreVar, slot)
            else
              @code << Inst.new(Op::LoadVar, slot)
              parse_assign
              @code << case op_kind
              when .plus_assign?  then Inst.new(Op::Add)
              when .minus_assign? then Inst.new(Op::Sub)
              when .mul_assign?   then Inst.new(Op::Mul)
              when .div_assign?   then Inst.new(Op::Div)
              else                     Inst.new(Op::Mod)
              end
              @code << Inst.new(Op::StoreVar, slot)
            end
            return
          end
        end
        parse_or
      end

      private def parse_or : Nil
        parse_and
        while at?(TokKind::Pipe)
          advance
          parse_and
          @code << Inst.new(Op::Or)
        end
      end

      private def parse_and : Nil
        parse_equality
        while at?(TokKind::Amp)
          advance
          parse_equality
          @code << Inst.new(Op::And)
        end
      end

      private def parse_equality : Nil
        parse_comparison
        while at?(TokKind::Eq) || at?(TokKind::Neq)
          k = advance.kind
          parse_comparison
          @code << Inst.new(k.eq? ? Op::Eq : Op::Neq)
        end
      end

      private def parse_comparison : Nil
        parse_add
        while at?(TokKind::Lt) || at?(TokKind::Lte) || at?(TokKind::Gt) || at?(TokKind::Gte)
          k = advance.kind
          parse_add
          @code << case k
          when .lt?  then Inst.new(Op::Lt)
          when .lte? then Inst.new(Op::Lte)
          when .gt?  then Inst.new(Op::Gt)
          else            Inst.new(Op::Gte)
          end
        end
      end

      private def parse_add : Nil
        parse_mul
        while at?(TokKind::Plus) || at?(TokKind::Minus)
          k = advance.kind
          parse_mul
          @code << Inst.new(k.plus? ? Op::Add : Op::Sub)
        end
      end

      private def parse_mul : Nil
        parse_pow
        while at?(TokKind::Star) || at?(TokKind::Slash) || at?(TokKind::Percent)
          k = advance.kind
          parse_pow
          @code << case k
          when .star?  then Inst.new(Op::Mul)
          when .slash? then Inst.new(Op::Div)
          else              Inst.new(Op::Mod)
          end
        end
      end

      private def parse_pow : Nil
        parse_unary
        if at?(TokKind::Caret)
          advance
          parse_pow # right-associative
          @code << Inst.new(Op::Pow)
        end
      end

      private def parse_unary : Nil
        if at?(TokKind::Minus)
          advance
          parse_unary
          @code << Inst.new(Op::Neg)
        elsif at?(TokKind::Plus)
          advance
          parse_unary
        elsif at?(TokKind::Bang)
          advance
          parse_unary
          @code << Inst.new(Op::Not)
        else
          parse_primary
        end
      end

      private def parse_primary : Nil
        tok = peek
        case tok.kind
        when .number?
          advance
          @code << Inst.new(Op::PushConst, val: tok.num)
        when .ident?
          advance
          name = tok.text.downcase
          if at?(TokKind::LParen)
            parse_call(name)
          else
            case name
            when "pi"  then @code << Inst.new(Op::PushConst, val: Math::PI)
            when "e"   then @code << Inst.new(Op::PushConst, val: Math::E)
            when "phi" then @code << Inst.new(Op::PushConst, val: 1.618033988749895)
            else
              @code << Inst.new(Op::LoadVar, @ctx.slot(name))
            end
          end
        when .l_paren?
          advance
          parse_expr
          advance if at?(TokKind::RParen)
        else
          @code << Inst.new(Op::PushConst, val: 0.0)
        end
      end

      private def parse_call(name : String) : Nil
        advance # consume '('
        argc = 0
        unless at?(TokKind::RParen) || at?(TokKind::Eof)
          loop do
            parse_expr
            argc += 1
            if at?(TokKind::Comma)
              advance
            else
              break
            end
          end
        end
        advance if at?(TokKind::RParen)

        case {name, argc}
        when {"sin", 1}     then @code << Inst.new(Op::Sin)
        when {"cos", 1}     then @code << Inst.new(Op::Cos)
        when {"tan", 1}     then @code << Inst.new(Op::Tan)
        when {"asin", 1}    then @code << Inst.new(Op::Asin)
        when {"acos", 1}    then @code << Inst.new(Op::Acos)
        when {"atan", 1}    then @code << Inst.new(Op::Atan)
        when {"abs", 1}     then @code << Inst.new(Op::Abs)
        when {"sqrt", 1}    then @code << Inst.new(Op::Sqrt)
        when {"sqr", 1}     then @code << Inst.new(Op::Sqr)
        when {"exp", 1}     then @code << Inst.new(Op::Exp)
        when {"log", 1}     then @code << Inst.new(Op::Log)
        when {"log10", 1}   then @code << Inst.new(Op::Log10)
        when {"floor", 1}   then @code << Inst.new(Op::Floor)
        when {"ceil", 1}    then @code << Inst.new(Op::Ceil)
        when {"int", 1}     then @code << Inst.new(Op::Int)
        when {"sign", 1}    then @code << Inst.new(Op::Sign)
        when {"bnot", 1}    then @code << Inst.new(Op::Bnot)
        when {"rand", 1}    then @code << Inst.new(Op::Rand)
        when {"invsqrt", 1} then @code << Inst.new(Op::InvSqrt)
        when {"pow", 2}     then @code << Inst.new(Op::Pow)
        when {"atan2", 2}   then @code << Inst.new(Op::Atan2)
        when {"min", 2}     then @code << Inst.new(Op::Min)
        when {"max", 2}     then @code << Inst.new(Op::Max)
        when {"equal", 2}   then @code << Inst.new(Op::Equal)
        when {"above", 2}   then @code << Inst.new(Op::Above)
        when {"below", 2}   then @code << Inst.new(Op::Below)
        when {"bor", 2}     then @code << Inst.new(Op::Bor)
        when {"band", 2}    then @code << Inst.new(Op::Band)
        when {"bitor", 2}   then @code << Inst.new(Op::BitOr)
        when {"bitand", 2}  then @code << Inst.new(Op::BitAnd)
        when {"sigmoid", 2} then @code << Inst.new(Op::Sigmoid)
        when {"div", 2}     then @code << Inst.new(Op::Div)
        when {"mod", 2}     then @code << Inst.new(Op::Mod)
        when {"if", 3}      then @code << Inst.new(Op::If)
        else
          # Unknown function: pop extra args and leave 0.0
          argc.times { @code << Inst.new(Op::Pop) }
          @code << Inst.new(Op::PushConst, val: 0.0)
        end
      end
    end
  end
end
