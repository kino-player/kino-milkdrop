module Milkdrop
  # Real-time stereo FFT & beat energy analyzer fed from live decoded Float32 PCM.
  class AudioAnalyzer
    FFT_SIZE  = 1024
    NUM_BANDS =   64

    getter bass : Float32 = 0.0_f32
    getter mid : Float32 = 0.0_f32
    getter treble : Float32 = 0.0_f32
    getter energy : Float32 = 0.0_f32
    getter beat : Float32 = 0.0_f32
    getter bands : Slice(Float32) = Slice(Float32).new(NUM_BANDS, 0.0_f32)
    getter wave_l : Slice(Float32) = Slice(Float32).new(FFT_SIZE, 0.0_f32)
    getter wave_r : Slice(Float32) = Slice(Float32).new(FFT_SIZE, 0.0_f32)

    @ring_l = Slice(Float32).new(FFT_SIZE, 0.0_f32)
    @ring_r = Slice(Float32).new(FFT_SIZE, 0.0_f32)
    @write_pos : Int32 = 0
    @lock = Mutex.new

    @hann = Slice(Float64).new(FFT_SIZE) { |i| 0.5 * (1.0 - Math.cos(2.0 * Math::PI * i / (FFT_SIZE - 1))) }
    @re = Slice(Float64).new(FFT_SIZE, 0.0)
    @im = Slice(Float64).new(FFT_SIZE, 0.0)
    @bass_avg : Float32 = 0.05_f32

    def push_stereo(samples : Slice(Float32), frames : Int32) : Nil
      return if frames <= 0
      @lock.synchronize do
        pos = @write_pos
        frames.times do |i|
          l = samples[i * 2]
          r = samples[i * 2 + 1]
          @ring_l[pos] = l.finite? ? l.clamp(-2.0_f32, 2.0_f32) : 0.0_f32
          @ring_r[pos] = r.finite? ? r.clamp(-2.0_f32, 2.0_f32) : 0.0_f32
          pos = (pos + 1) & (FFT_SIZE - 1)
        end
        @write_pos = pos
      end
    end

    def push_mono(samples : Slice(Float32), frames : Int32) : Nil
      return if frames <= 0
      @lock.synchronize do
        pos = @write_pos
        frames.times do |i|
          s = samples[i]
          v = s.finite? ? s.clamp(-2.0_f32, 2.0_f32) : 0.0_f32
          @ring_l[pos] = v
          @ring_r[pos] = v
          pos = (pos + 1) & (FFT_SIZE - 1)
        end
        @write_pos = pos
      end
    end

    def reset : Nil
      @lock.synchronize do
        @ring_l.fill(0.0_f32)
        @ring_r.fill(0.0_f32)
        @write_pos = 0
      end
      @bands.fill(0.0_f32)
      @wave_l.fill(0.0_f32)
      @wave_r.fill(0.0_f32)
      @bass = 0.0_f32
      @mid = 0.0_f32
      @treble = 0.0_f32
      @energy = 0.0_f32
      @beat = 0.0_f32
    end

    # Snapshots the latest 1024 stereo samples, runs radix-2 FFT, and updates
    # smoothed bass/mid/treble, 64-band log spectrum, and beat detector.
    def analyze(dt : Float64) : Nil
      @lock.synchronize do
        pos = @write_pos
        FFT_SIZE.times do |i|
          idx = (pos + i) & (FFT_SIZE - 1)
          l = @ring_l[idx]
          r = @ring_r[idx]
          @wave_l[i] = l
          @wave_r[i] = r
          @re[i] = (l + r).to_f64 * 0.5 * @hann[i]
          @im[i] = 0.0
        end
      end

      fft_in_place(@re, @im)

      half = FFT_SIZE // 2
      NUM_BANDS.times do |b|
        f0 = (1.0 * (half.to_f64 ** (b.to_f64 / NUM_BANDS))).to_i.clamp(1, half - 1)
        f1 = (1.0 * (half.to_f64 ** ((b + 1).to_f64 / NUM_BANDS))).to_i.clamp(f0 + 1, half)
        sum = 0.0
        (f0...f1).each do |k|
          mag = Math.sqrt(@re[k] * @re[k] + @im[k] * @im[k]) / (FFT_SIZE * 0.25)
          sum += mag
        end
        avg = (sum / (f1 - f0)).to_f32
        val = (Math.log10(1.0 + avg * 18.0) * 0.85).to_f32.clamp(0.0_f32, 1.5_f32)
        prev = @bands[b]
        @bands[b] = val > prev ? (prev * 0.35_f32 + val * 0.65_f32) : (prev * 0.84_f32 + val * 0.16_f32)
      end

      raw_bass = range_avg(0, 12)
      raw_mid = range_avg(12, 36)
      raw_treble = range_avg(36, NUM_BANDS)

      @bass = @bass * 0.55_f32 + raw_bass * 0.45_f32
      @mid = @mid * 0.60_f32 + raw_mid * 0.40_f32
      @treble = @treble * 0.60_f32 + raw_treble * 0.40_f32
      @energy = (@bass * 0.5_f32 + @mid * 0.35_f32 + @treble * 0.15_f32).clamp(0.0_f32, 1.5_f32)

      @bass_avg = @bass_avg * 0.96_f32 + raw_bass * 0.04_f32
      if raw_bass > @bass_avg * 1.38_f32 && raw_bass > 0.18_f32
        @beat = 1.0_f32
      else
        @beat = {@beat - (dt * 3.8).to_f32, 0.0_f32}.max
      end
    end

    private def range_avg(b0 : Int32, b1 : Int32) : Float32
      sum = 0.0_f32
      (b0...b1).each { |i| sum += @bands[i] }
      sum / (b1 - b0)
    end

    private def fft_in_place(re : Slice(Float64), im : Slice(Float64)) : Nil
      n = re.size
      j = 0
      (1...n).each do |i|
        bit = n >> 1
        while (j & bit) != 0
          j ^= bit
          bit >>= 1
        end
        j ^= bit
        if i < j
          re[i], re[j] = re[j], re[i]
          im[i], im[j] = im[j], im[i]
        end
      end

      len = 2
      while len <= n
        half = len >> 1
        ang = -2.0 * Math::PI / len
        w_re = Math.cos(ang)
        w_im = Math.sin(ang)
        i = 0
        while i < n
          cur_re = 1.0
          cur_im = 0.0
          half.times do |k|
            u_re = re[i + k]
            u_im = im[i + k]
            v_re = re[i + k + half] * cur_re - im[i + k + half] * cur_im
            v_im = re[i + k + half] * cur_im + im[i + k + half] * cur_re
            re[i + k] = u_re + v_re
            im[i + k] = u_im + v_im
            re[i + k + half] = u_re - v_re
            im[i + k + half] = u_im - v_im
            next_re = cur_re * w_re - cur_im * w_im
            cur_im = cur_re * w_im + cur_im * w_re
            cur_re = next_re
          end
          i += len
        end
        len <<= 1
      end
    end
  end
end
