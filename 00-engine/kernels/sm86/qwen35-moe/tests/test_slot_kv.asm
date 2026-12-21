; Exercise the real slot switch and KV growth code with two disjoint K/V
; spans. One FP16 plane takes 1 MiB per 512 positions.
%define PAGED_KV
%include "tests/slot_http.asm"
%define QKV 24
section .data
kv_span: dq 2<<20
kv_half: db 1
kvwidth: dq 1024
nlayer: dq 1
section .rodata
expected_maps:
    dd 0x1000000,0x2000000      ; slot 0 maps two MiB in one pass
    dd 0x3000000,0x4000000,0x3100000,0x4100000
section .bss
layers: resb 320
kv_backed: resq 1
maps: resd 1
section .text
%include "kv_cover.inc"
gpu_commit_kv:
    mov eax,[maps]
    mov ecx,1<<20
    cmp eax,2
    jae .width
    shl ecx,1
.width:
    cmp rdi,rcx
    jne bad_map
    cmp eax,6
    jae bad_map
    mov eax,[expected_maps+rax*4]
    cmp rsi,rax
    jne bad_map
    inc dword [maps]
    mov edx,[maps]              ; unique allocation handle
    ret

gpu_free_kv:
    cmp edi,[maps]
    jne bad_map
    dec dword [maps]
    ret

global check_slot_kv
check_slot_kv:
    mov qword [state_ptrs],0x1000000
    mov qword [state_ptrs+8],0x2000000
    mov edi,513
    call kv_cover
    mov edi,1
    call slot_select
    mov qword [state_ptrs],0x3000000
    mov qword [state_ptrs+8],0x4000000
    mov edi,1
    call kv_cover
    cmp dword [maps],4
    jne bad_map
    xor edi,edi
    call slot_select
    mov edi,513
    call kv_cover
    cmp dword [maps],4
    jne bad_map
    mov edi,1
    call slot_select
    mov edi,513
    call kv_cover
    cmp dword [maps],6
    jne bad_map
    call kv_release
    call kv_release
    cmp dword [maps],0
    jne bad_map
    jmp success

; Report the number of mapping calls completed at the first mismatch.
bad_map:
    mov edi,[maps]
    test edi,edi
    jnz exit
    jmp fail_gpu
