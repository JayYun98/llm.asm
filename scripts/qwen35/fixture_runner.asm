; Test entry point for the production v3 loader and single-token forward pass.
%include "constants.inc"

global _start
extern model_init, kv_reserve, transformer_forward, model_free, g_ctx, g_model_err
extern sys_write_all, write_cstr, sys_exit_group

section .text
_start:
    cmp     qword [rsp], 2
    jne     .fail
    mov     rdi, [rsp + 16]             ; model path
    xor     esi, esi
    call    model_init
    test    rax, rax
    jnz     .load_error
    mov     edi, 3
    call    kv_reserve
    test    rax, rax
    jnz     .fail

    lea     rbx, [rel g_ctx]
    lea     rax, [rel tap]
    mov     [rbx + CTX_TAP_FN], rax
    xor     r12d, r12d
.step:
    lea     edi, [r12 + 32]             ; fixture tokens A, B, C
    mov     rsi, r12
    mov     edx, 1
    call    transformer_forward

    mov     edi, 1
    mov     rsi, [rbx + CTX_BUF_LOGITS]
    mov     edx, 256 * 4                ; all nonzero fixture output rows are here
    call    sys_write_all
    inc     r12d
    cmp     r12d, 3
    jb      .step
    call    model_free
    xor     edi, edi
    jmp     sys_exit_group

.load_error:
    mov     rsi, [rel g_model_err]
    test    rsi, rsi
    jz      .fail
    mov     edi, 2
    call    write_cstr
.fail:
    mov     edi, 2
    jmp     sys_exit_group

; For each token the stream is embedding, every layer, final norm, then logits.
tap:
    mov     edi, 1
    mov     rsi, rdx
    lea     rdx, [rcx * 4]
    jmp     sys_write_all
