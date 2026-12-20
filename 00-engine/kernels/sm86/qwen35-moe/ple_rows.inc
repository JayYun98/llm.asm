; One warp projects a BF16 weight row against four PLE inputs.
; grid=(2560,ceil(batch/4),1), 128 threads, 34 registers, 1 KiB shared.
; c0: key, value, outK, outV, embedding matrix, batch.
KERNEL k_q4_ple_bf16
    SPECIAL R0, SR_TID_X
    SPECIAL R1, SR_CTAID_X
    SPECIAL R2, SR_CTAID_Y
    S_MOV_C0 R3, 0x188, ALU
    S_SHF_R_U32_I R9, R0, 5, ALU
    S_LOP3_I R0, R0, 31, LOP3_AND, ALU
    S_IMAD_I R1, R1, 4, R9, ALU
    S_SHL_I R2, R2, 2, ALU
    PTR R4, 0
    PTR R6, 2
    S_MOV_I R8, 8192, ALU
    S_ISETP_U32_I CMP_GE, P0, R1, 8192, CTRL_YLD(13)
    S_MOV_C0 R4, 0x168, ALU, PRED_P0
    S_MOV_C0 R5, 0x16c, ALU, PRED_P0
    S_MOV_C0 R6, 0x178, ALU, PRED_P0
    S_MOV_C0 R7, 0x17c, ALU, PRED_P0
    S_MOV_I R8, 2048, ALU, PRED_P0
    S_IADD3_I R1, R1, -8192, RZ, ALU, PRED_P0
    ADDR R4, R4, R1, 4096
    ADDR R4, R4, R0, 2
    PTR R10, 4
    ; Only the last tile can be short. Read row zero in unused lanes
    ; and suppress their stores, preserving k_gemv_bf16's FMA order.
%assign ple_i 0
%rep 4
    S_IADD3_I R9, R2, ple_i, RZ, ALU
    S_ISETP_U32_R CMP_GE, P0, R9, R3, CTRL_YLD(13)
    S_SEL_R R9, RZ, R9, P0, ALU
    ADDR (12+ple_i*2), R10, R9, 8192
%assign ple_i ple_i+1
%endrep
    S_MOV_I R9, 0, ALU
    S_MOV_I R31, 1, ALU
%assign ple_i 0
%rep 4
    ADDR (12+ple_i*2), (12+ple_i*2), R0, 4
    S_MOV_I (20+ple_i), 0, ALU
%assign ple_i ple_i+1
%endrep
.dot:
    S_LDG_E_U16 R28, R4, 0, CTRL_WR(0,1)
%assign ple_i 0
%rep 4
    S_LDG_E (24+ple_i), (12+ple_i*2), 0, CTRL_WR(1+ple_i,2)
%assign ple_i ple_i+1
%endrep
    S_SHL_I R28, R28, 16, CTRL_WAIT(31,6)
    S_IADD3_I R9, R9, 32, RZ, ALU
    ADDR R4, R4, R31, 64
%assign ple_i 0
%rep 4
    S_FFMA_R (20+ple_i), R28, (24+ple_i), (20+ple_i), CTRL_ALU(1)
    ADDR (12+ple_i*2), (12+ple_i*2), R31, 128
%assign ple_i ple_i+1
%endrep
    S_ISETP_U32_I CMP_LT, P0, R9, 2048, CTRL_YLD(13)
    S_BRA .dot, PRED_P0
%assign ple_i 0
%rep 4
    REDUCE (20+ple_i), R29, S_FADD_R
%assign ple_i ple_i+1
%endrep
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, ALU
%assign ple_i 0
%rep 4
    S_ISETP_U32_R CMP_GE, P0, R2, R3, CTRL_YLD(13)
    S_EXIT PRED_P0, ALU
    S_IMAD_R R9, R2, R8, R1, ALU
    ADDR R10, R6, R9, 4
    PUT R10, 0, (20+ple_i)
    S_IADD3_I R2, R2, 1, RZ, ALU
%assign ple_i ple_i+1
%endrep
%undef ple_i
    FINISH

; Fused PLE for independent rows of the 2048-wide Qwen4 model.
; CTA=(stream, row), 256 threads. Each holds two float4 fragments.
; 0..2: key, R, value; 3..5: key/query/conv RMS weights;
; 6..7: gated / normalized outputs; 0x40: eps; 0x44: 1/sqrt(dim).
; 50 registers, 1 KiB shared. The input and two outputs are disjoint.

%macro PLE_READ8 4 ; dst, pointer in args, offset in floats, barrier
    PTR R6, %2
    S_IMAD_WIDE_U32_I R6, %3, 4, R6, CTRL_ALU(6)
    S_LDG_E_128 %1, R6, 0, CTRL_WR_RD_WAIT(%4, 5, 0, 1)
    S_LDG_E_128 (%1+4), R6, 4096, CTRL_WR_RD_WAIT(%4, 5, 0, 2)
    S_NOP CTRL_WAIT(32, 1)
%endmacro

%macro PLE_RMS 3 ; data, weight slot, smem
    PLE_READ8 R24, %2, R4, 2
    S_FMUL_R R13, %1, %1, CTRL_WAIT(2, 1)
    S_FMUL_R R14, (%1+1), (%1+1), CTRL_ALU(4)
    %assign %%i 2
    %rep 3
        S_FFMA_R R13, (%1+%%i), (%1+%%i), R13, CTRL_ALU(1)
        S_FFMA_R R14, (%1+%%i+1), (%1+%%i+1), R14, CTRL_ALU(4)
        %assign %%i %%i+2
    %endrep
    S_FADD_R R13, R13, R14, CTRL_ALU(6)
    %assign Q4_SUM_BASE %3
    %include "stream_sum.inc"
    S_FFMA_R R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU MUFU_RSQ, R13, R13, CTRL_WR(0, 4)

    %assign %%i 0
    %rep 8
        S_FMUL_R (%1+%%i), (%1+%%i), R13, CTRL_WAIT((%%i=0)*5, 1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_FMUL_R (%1+%%i), (%1+%%i), (24+%%i), CTRL_ALU(1+5*(%%i=7))
        %assign %%i %%i+1
    %endrep
%endmacro

%macro PLE_WRITE8 1
    PTR R36, %1
    S_IMAD_WIDE_U32_I R36, R5, 4, R36, CTRL_ALU(6)
    S_STG_E_128 R36, 0, R16, CTRL_RD(5, 1)
    S_STG_E_128 R36, 4096, R20, CTRL_RD(5, 2)
    S_NOP CTRL_WAIT(32, 1)
%endmacro

KERNEL k_q4_ple_gate
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R38, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R11, 0x1a0, CTRL_ALU(1)
    S_MOV_I R12, 0x3a000000, CTRL_ALU(1) ; 1/2048
    S_MOV_C0 R39, 0x1a4, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_SHL_I R15, R0, 2, CTRL_ALU(6)
    S_IMAD_I R4, R1, 2048, R15, CTRL_WAIT(2, 1)
    S_IMAD_I R10, R38, 2048, R15, CTRL_WAIT(4, 6)
    S_IMAD_I R5, R38, 8192, R4, CTRL_ALU(6)

    ; Match two k_hc_norm4 calls, including intermediate FP32 rounding.
    PLE_READ8 R40, 0, R5, 1
    PLE_RMS R40, 3, 0
    PLE_READ8 R16, 1, R5, 1
    PLE_RMS R16, 4, 32
    S_MOV_I R13, F32_ZERO, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        S_FFMA_R R13, (40+_i), (16+_i), R13, CTRL_ALU(4)
        %assign _i _i+1
    %endrep
    %assign Q4_SUM_BASE 64
    %include "stream_sum.inc"
    S_FMUL_R R13, R13, R39, CTRL_ALU(6)
    %include "ple_sigmoid.inc"
    PLE_READ8 R16, 2, R10, 1
    %assign _i 0
    %rep 8
        S_FMUL_R (16+_i), (16+_i), R28, CTRL_WAIT((_i=0)*3, 1+5*(_i=7))
        %assign _i _i+1
    %endrep
    PLE_WRITE8 6
    PLE_RMS R16, 5, 96
    PLE_WRITE8 7
    FINISH

%unmacro PLE_READ8 4
%unmacro PLE_RMS 3
%unmacro PLE_WRITE8 1
