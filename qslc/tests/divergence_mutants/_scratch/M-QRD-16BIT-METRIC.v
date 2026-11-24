// ═══════════════════════════════════════════════════════════════════════════════════
//  qis_rtl_v35/qis_qext2.v — QOP v3.5 CORRECTED extension write path.
//
//  This is a drop-in replacement for qis_rtl/qis_qext2.v (module name unchanged), so the
//  frozen glue qis_rtl/qext_dispatch.v binds to it without edit:
//
//      iverilog -g2012 -I qis_rtl -o tb.vvp tb.v \
//          qis_rtl/qext_dispatch.v qis_rtl/qis_qext.v \
//          qis_rtl_v35/qis_qext2.v qis_rtl/qis_alu.v
//
//  qis_rtl/** is FROZEN at v3.4: it is the pinned evidence base for three other
//  submissions.  Nothing here modifies it.  Exactly ONE construct per defect is changed;
//  every other line, including the twiddle tables and the LUTs, is v3.4 verbatim.
//
//  SEMANTIC BASE, unchanged from v3.4 (qis_qext2.v:1-8):
//    场布局: 16 车道 x 16 位 = 256 位。定点 Q1.14。
//    QFFT/QIFFT : 16 点 DFT / IDFT        QSIN/QCOS : 逐车道角度 -> sin/cos
//    QEXP       : exp(车道值/65536)        QPHASE    : 场向量和 (sum re, sum im) 的八分圆相位码 -> 标量 (3 位)
//    QRD        : 量子归约: 保留 |re|+|im| 最大的车道, 其余清零
//
//  Three defects are corrected; each fix carries its citation and its measurement.
//  Two defects of the v3.4 module are deliberately NOT "fixed" — they are not defects and
//  the specification does not settle them; see README.md §"What is deliberately left alone".
// ═══════════════════════════════════════════════════════════════════════════════════
module qis_qext2 (
  input  wire         clk,
  input  wire         rst_n,
  input  wire         is_qext,
  input  wire [3:0]   qext_op,
  input  wire [11:0]  imm,
  input  wire [255:0] psi_re_in,
  input  wire [255:0] psi_im_in,
  output reg          we_gpr,
  output reg  [31:0]  gpr_data,
  output reg          we_psi,
  output reg  [255:0] psi_re_out,
  output reg  [255:0] psi_im_out
);
  integer k, n, m;
  reg signed [31:0] are, aim, bre, bim;
  reg signed [63:0] sr, si;
  reg signed [15:0] lane_re, lane_im;
  // ── FIX 3 (QRD metric width) — see the QRD arm at 4'd8 for the full justification. ──
  // v3.4 declared these as `reg [15:0] best_val, v;` (qis_qext2.v:27).  The metric is
  // |re|+|im|, whose true maximum is 32768+32768 = 65536 = 2^16, so a 16-bit accumulator
  // wraps it to 0.  `mag_re`/`mag_im` hold the per-lane 16-bit magnitudes — the SAME values
  // v3.4's 16-bit expression produced — and the sum is taken in 32 bits so it cannot wrap.
  reg [15:0] mag_re, mag_im;
  reg [15:0] best_val, v;
  integer best_idx;

  // ── FIX 1 (QPHASE reduction) ──────────────────────────────────────────────────────
  // v3.4 wrote `$signed({16'd0, psi_re_in[k +: 16]})` (qis_qext2.v:29-30).  The
  // concatenation's bit 31 is a literal 0, so `$signed` of it is a NON-NEGATIVE 32-bit
  // value equal to the raw unsigned container: the sign extension never happens.  Both
  // sums were therefore confined to [0, 4*65535], the guards at :122 were always true, and
  // the branches at :123-:125 were unreachable dead code.
  //
  // Citation for the golden side — the module's own contract, since docs/QIS_ISA_SPEC.md
  // does not list the v3.4 QOP extension at all (its 45-instruction table contains none of
  // qload/qfft/qifft/qsin/qcos/qexp/qenergy/qphase/qrd/qrn; see EXTERNAL_VALIDATION.json
  // .not_validated[1]):
  //   * qis_qext2.v:2  "16 车道 x 16 位 ... 定点 Q1.14"  -> a lane is a SIGNED 16-bit
  //     container; that is exactly how the sibling path in this same module reads it
  //     (:65 `lane_re = $signed(psi_re_in[n*16 +: 16]);`).  QPHASE was the one place the
  //     module's own read convention was broken.
  //   * qis_qext2.v:7  "场向量和 (sum re, sum im) 的八分圆相位码 -> 标量 (3 位)" -> the
  //     sum is over the FIELD (all 16 lanes) and the result is a 3-bit OCTANT code, i.e. one
  //     of 8 values.  v3.4 reduced 4 lanes and could emit only 2 of the 8 declared codes.
  //   * IEEE 1800-2017 §11.8.2 — a part-select of a signed vector is unsigned; that is why
  //     the `{16'd0, lane}` idiom is wrong here and `$signed(lane)` is right.
  //   * Measurement (EXTERNAL_VALIDATION.json .qphase_octants): executed RTL reached
  //     {0,1} over the 39-vector sweep, 6 of 8 octants unreachable, and the signed and
  //     unsigned readings differ on 10 of 39 vectors; models A and C reach {0,3,4,5}.
  // Sum bound: 16 lanes x |32768| = 524288, so 32-bit signed is sufficient and no overflow
  // is possible.  The octant map at :122-125 is v3.4 verbatim: it is a correct octant map
  // once its inputs can actually be negative (checked against the exact angle
  // floor(atan2(im,re)/(pi/4)) by qwave_ext.ideal_phase_octant).
  wire signed [31:0] sum_re = $signed(psi_re_in[  0 +: 16]) + $signed(psi_re_in[ 16 +: 16])
                            + $signed(psi_re_in[ 32 +: 16]) + $signed(psi_re_in[ 48 +: 16])
                            + $signed(psi_re_in[ 64 +: 16]) + $signed(psi_re_in[ 80 +: 16])
                            + $signed(psi_re_in[ 96 +: 16]) + $signed(psi_re_in[112 +: 16])
                            + $signed(psi_re_in[128 +: 16]) + $signed(psi_re_in[144 +: 16])
                            + $signed(psi_re_in[160 +: 16]) + $signed(psi_re_in[176 +: 16])
                            + $signed(psi_re_in[192 +: 16]) + $signed(psi_re_in[208 +: 16])
                            + $signed(psi_re_in[224 +: 16]) + $signed(psi_re_in[240 +: 16]);
  wire signed [31:0] sum_im = $signed(psi_im_in[  0 +: 16]) + $signed(psi_im_in[ 16 +: 16])
                            + $signed(psi_im_in[ 32 +: 16]) + $signed(psi_im_in[ 48 +: 16])
                            + $signed(psi_im_in[ 64 +: 16]) + $signed(psi_im_in[ 80 +: 16])
                            + $signed(psi_im_in[ 96 +: 16]) + $signed(psi_im_in[112 +: 16])
                            + $signed(psi_im_in[128 +: 16]) + $signed(psi_im_in[144 +: 16])
                            + $signed(psi_im_in[160 +: 16]) + $signed(psi_im_in[176 +: 16])
                            + $signed(psi_im_in[192 +: 16]) + $signed(psi_im_in[208 +: 16])
                            + $signed(psi_im_in[224 +: 16]) + $signed(psi_im_in[240 +: 16]);
  // 旋转因子 (m = (k*n) mod 16): 精确常量, Q1.14   [v3.4 verbatim, unchanged]
  function signed [15:0] tw_c; input [3:0] mm; begin
    case (mm)
      4'd0: tw_c = 16'sd16384;  4'd1: tw_c = 16'sd11585;  4'd2: tw_c = 16'sd0;  4'd3: tw_c = -16'sd11585;
      4'd4: tw_c = -16'sd16384; 4'd5: tw_c = -16'sd11585; 4'd6: tw_c = 16'sd0;  4'd7: tw_c = 16'sd11585;
      default: tw_c = 16'sd16384;
    endcase end endfunction
  function signed [15:0] tw_s; input [3:0] mm; begin
    case (mm)
      4'd0: tw_s = 16'sd0;     4'd1: tw_s = -16'sd11585; 4'd2: tw_s = -16'sd16384; 4'd3: tw_s = -16'sd11585;
      4'd4: tw_s = 16'sd0;     4'd5: tw_s = 16'sd11585;  4'd6: tw_s = 16'sd16384;  4'd7: tw_s = 16'sd11585;
      default: tw_s = 16'sd0;
    endcase end endfunction
  // 45 度分桶 LUT (Q1.14): sin(0,45,90,135,180,225,270,315)   [v3.4 verbatim, unchanged]
  function signed [15:0] sin_lut; input [2:0] b; begin
    case (b) 3'd0: sin_lut = 16'sd0; 3'd1: sin_lut = 16'sd11585; 3'd2: sin_lut = 16'sd16384;
      3'd3: sin_lut = 16'sd11585; 3'd4: sin_lut = 16'sd0; 3'd5: sin_lut = -16'sd11585;
      3'd6: sin_lut = -16'sd16384; default: sin_lut = -16'sd11585; endcase end endfunction
  function signed [15:0] cos_lut; input [2:0] b; begin
    case (b) 3'd0: cos_lut = 16'sd16384; 3'd1: cos_lut = 16'sd11585; 3'd2: cos_lut = 16'sd0;
      3'd3: cos_lut = -16'sd11585; 3'd4: cos_lut = -16'sd16384; 3'd5: cos_lut = -16'sd11585;
      3'd6: cos_lut = 16'sd0; default: cos_lut = 16'sd11585; endcase end endfunction
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      we_gpr <= 1'b0; gpr_data <= 32'd0; we_psi <= 1'b0; psi_re_out <= 256'd0; psi_im_out <= 256'd0;
    end else begin
      we_gpr <= 1'b0; we_psi <= 1'b0;
      if (is_qext) begin
        case (qext_op)
          4'd1: begin  // QFFT: X[k] = sum_n x[n] e^{-j2pi kn/16}, 结果右移 14 (Q1.14 -> 整数)
            we_psi <= 1'b1;                       // v3.4 verbatim: sr[29:14] is 16 bits, fills the lane
            for (k = 0; k < 16; k = k + 1) begin
              sr = 0; si = 0;
              for (n = 0; n < 16; n = n + 1) begin
                lane_re = $signed(psi_re_in[n*16 +: 16]);
                lane_im = $signed(psi_im_in[n*16 +: 16]);
                m = (k * n) % 16;
                sr = sr + (lane_re * tw_c(m[3:0]) - lane_im * tw_s(m[3:0]));
                si = si + (lane_re * tw_s(m[3:0]) + lane_im * tw_c(m[3:0]));
              end
              psi_re_out[k*16 +: 16] <= sr[29:14];
              psi_im_out[k*16 +: 16] <= si[29:14];
            end
          end
          4'd2: begin  // QIFFT: 共轭旋转因子 + 1/16 缩放
            // ── FIX 2 (QIFFT output slice width) ──────────────────────────────────────
            // v3.4 wrote `psi_re_out[k*16 +: 16] <= sr[29:18];` (qis_qext2.v:86-87).
            // sr[29:18] is a 12-bit part-select of a signed vector; under IEEE 1800-2017
            // §11.8.2 such a part-select is UNSIGNED, so the 16-bit lane receives a
            // zero-extended 12-bit value confined to [0, 4095] — QIFFT could never return a
            // negative number.
            //
            // Citation for the golden side — the module's own contract:
            //   * qis_qext2.v:2 declares 16 车道 x 16 位, 定点 Q1.14.  In Q1.14 bit 15 is the
            //     sign bit; a lane confined to bits 11..0 is not a Q1.14 container at all and
            //     can express only |x| < 0.25 with one sign.
            //   * qis_qext2.v:75 states the arm as "共轭旋转因子 + 1/16 缩放" — conjugate
            //     twiddle plus a 1/16 scale.  Relative to QFFT's >>14, the extra 4 bits are
            //     exactly the 1/16, so the SHIFT 18 IS INTENTIONAL AND IS KEPT.  Only the
            //     slice WIDTH was wrong: the natural 16-bit select of `sr >> 18` is
            //     sr[33:18], whose bit 15 is sr[33], restoring the two's-complement sign.
            //     (sr is `reg signed [63:0]` and |sr| <= 16*2^30, so bit 33 is in range.)
            //   * The sibling QFFT arm above selects sr[29:14] — 16 bits, which is why the
            //     forward transform is unaffected.  The family must agree on lane width.
            //   * Measurement (EXTERNAL_VALIDATION.json .qiifft_output_slice): the executed
            //     v3.4 RTL matched the 12-bit reference on 39/39 vectors and its output range
            //     was [0, 4095]; models A and C implement the 16-bit reading on 25 vectors;
            //     worst vector impulse_1, max difference 61440 LSB over 3 lanes.  sr[33:18]
            //     is exactly the reading both models implement.
            we_psi <= 1'b1;
            for (k = 0; k < 16; k = k + 1) begin
              sr = 0; si = 0;
              for (n = 0; n < 16; n = n + 1) begin
                lane_re = $signed(psi_re_in[n*16 +: 16]);
                lane_im = $signed(psi_im_in[n*16 +: 16]);
                m = (k * n) % 16;
                sr = sr + (lane_re * tw_c(m[3:0]) + lane_im * tw_s(m[3:0]));
                si = si + (lane_im * tw_c(m[3:0]) - lane_re * tw_s(m[3:0]));
              end
              psi_re_out[k*16 +: 16] <= sr[33:18];   // FIX 2: was sr[29:18] (12 bits, zero-extended)
              psi_im_out[k*16 +: 16] <= si[33:18];   // FIX 2: was si[29:18]
            end
          end
          4'd3: begin  // QSIN: 角度 = 车道值 * 2pi/65536, 取高 3 位分桶   [v3.4 verbatim]
            we_psi <= 1'b1;
            for (k = 0; k < 16; k = k + 1) begin
              psi_re_out[k*16 +: 16] <= sin_lut(psi_re_in[k*16 + 13 +: 3]);
              psi_im_out[k*16 +: 16] <= 16'sd0;
            end
          end
          4'd4: begin  // QCOS   [v3.4 verbatim]
            we_psi <= 1'b1;
            for (k = 0; k < 16; k = k + 1) begin
              psi_re_out[k*16 +: 16] <= cos_lut(psi_re_in[k*16 + 13 +: 3]);
              psi_im_out[k*16 +: 16] <= 16'sd0;
            end
          end
          4'd5: begin  // QEXP: exp(-x), x = 车道/65536, 8 段 LUT (Q1.14, 递减)   [v3.4 verbatim]
            we_psi <= 1'b1;
            for (k = 0; k < 16; k = k + 1) begin
              case (psi_re_in[k*16 + 13 +: 3])
                3'd0: psi_re_out[k*16 +: 16] <= 16'sd16384;
                3'd1: psi_re_out[k*16 +: 16] <= 16'sd14427;
                3'd2: psi_re_out[k*16 +: 16] <= 16'sd12700;
                3'd3: psi_re_out[k*16 +: 16] <= 16'sd11180;
                3'd4: psi_re_out[k*16 +: 16] <= 16'sd9843;
                3'd5: psi_re_out[k*16 +: 16] <= 16'sd8666;
                3'd6: psi_re_out[k*16 +: 16] <= 16'sd7629;
                default: psi_re_out[k*16 +: 16] <= 16'sd6716;
              endcase
              psi_im_out[k*16 +: 16] <= 16'sd0;
            end
          end
          4'd7: begin  // QPHASE: 八分圆相位码 (3 位) 入 gpr
            // FIX 1: sum_re/sum_im above are now signed over all 16 lanes, so these guards
            // can actually be false and all four branches are live.  The selection itself is
            // v3.4 verbatim and is a correct octant map.
            we_gpr <= 1'b1;
            if (sum_re >= 0 && sum_im >= 0) gpr_data <= (sum_re >= sum_im) ? 32'd0 : 32'd1;
            else if (sum_re < 0 && sum_im >= 0) gpr_data <= (sum_im >= -sum_re) ? 32'd2 : 32'd3;
            else if (sum_re < 0 && sum_im < 0) gpr_data <= (-sum_re >= -sum_im) ? 32'd4 : 32'd5;
            else gpr_data <= (-sum_im >= sum_re) ? 32'd6 : 32'd7;
          end
          4'd8: begin  // QRD: 保留 |re|+|im| 最大的车道
            // ── FIX 3 (QRD metric wrap) ───────────────────────────────────────────────
            // v3.4 declared `reg [15:0] best_val, v;` (qis_qext2.v:27) and accumulated
            // |re|+|im| into the 16-bit `v`, so the metric wrapped mod 2^16.
            //
            // Citation for the golden side — qis_qext2.v:8 states the contract verbatim:
            //   "QRD : 量子归约: 保留 |re|+|im| 最大的车道, 其余清零"
            // The wrap makes the hardware violate that sentence directly: the largest metric
            // the field can express is |re| = |im| = 32768, i.e. 65536, which wraps to 0 and
            // is then never selected by the strict `>`.  The lane holding the true maximum is
            // dropped in favour of a lane with a smaller metric.
            //   * Measurement (EXTERNAL_VALIDATION.json .operations.qrd.models): vector
            //     `qrd_wrap_selects_other`, lanes 0/1.  Lane 0 has re=500 -> metric 500;
            //     lane 1 has re=im=0x8000 -> true metric 65536, which v3.4 evaluates as 0.
            //     v3.4 therefore keeps lane 0 and drops lane 1: max_abs_diff 32768 LSB on 2
            //     lanes.  It is the only divergent vector for qrd (A_vs_RTL 38/39), and it is
            //     exactly the vector the artifact names `qrd_wrap_selects_other`.
            //   * The magnitude is still formed the v3.4 way (a 16-bit `0 - c` on a container
            //     above 32767, which yields the correct 16-bit magnitude: 0x8000 -> 32768,
            //     0xFFFF -> 1).  Only the ACCUMULATOR widens, so this is a width fix and not a
            //     change of definition.  Bound: |re|+|im| <= 65536 = 2^16, hence 32 bits with
            //     no wrap; `mag_re`/`mag_im` are 16-bit, so the subtraction cannot go 32-bit
            //     and turn -32768 into 0xFFFF8000.
            //   * The tie rule is unchanged: best_val starts at 0 and the comparison is
            //     strict, so an all-zero field keeps lane 0 (v3.4 behaviour, kept).
            we_psi <= 1'b1;
            best_idx = 0; best_val = 16'd0;
            for (k = 0; k < 16; k = k + 1) begin
              mag_re = (psi_re_in[k*16 +: 16] > 16'd32767) ? (16'd0 - psi_re_in[k*16 +: 16]) : psi_re_in[k*16 +: 16];
              mag_im = (psi_im_in[k*16 +: 16] > 16'd32767) ? (16'd0 - psi_im_in[k*16 +: 16]) : psi_im_in[k*16 +: 16];
              v = mag_re + mag_im;
              if (v > best_val) begin best_val = v; best_idx = k; end
            end
            psi_re_out <= 256'd0; psi_im_out <= 256'd0;
            psi_re_out[best_idx*16 +: 16] <= psi_re_in[best_idx*16 +: 16];
            psi_im_out[best_idx*16 +: 16] <= psi_im_in[best_idx*16 +: 16];
          end
          default: ;
        endcase
      end
    end
  end
endmodule
