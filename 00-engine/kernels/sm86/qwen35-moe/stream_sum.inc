; Sum 256 FP32 partials without changing either reduction tree.
; R2/R3: lane/warp, R13: input/output, clobbers R14:R15, R32:R35.
; Disjoint offsets avoid a warp reusing a previous reduction's SMEM
; while other warps are still reading it.
%ifndef Q4_SUM_BASE
    %define Q4_SUM_BASE 0
%endif
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, Q4_SUM_BASE, R13, CTRL_RD(RB120(5), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R13/R14, w LDG read R34 (3.7)

    S_LDS_128           R32, RZ, Q4_SUM_BASE, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, (Q4_SUM_BASE+16), CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
%undef Q4_SUM_BASE
