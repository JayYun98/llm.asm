bits 64
default rel
%define Q4_MIXED
%define QKV 24
section .data
nlayer: dq 3
kvwidth: dq 512
kv_half: db 1
mtp_ready: db 0
section .bss
layers: resb 960
slot_current: resd 1
allocated: resd 1
tables: resb 16*12288
section .text
%include "kv_blocks.inc"
alloc_checked:
    test esi,esi
    jz .data
    imul eax,[slot_current],12288
    add eax,tables
    ret
.data:
    cmp rdi,1<<20
    jne fail_gpu
    inc dword [allocated]
    mov eax,[allocated]
    shl eax,20
    ret

global _start
_start:
    mov qword [layers+320+QKV],1
    call kv_setup
    mov edi,257
    call kv_blocks_cover
    cmp qword [tables+8],2<<20
    jne fail_gpu
    cmp qword [tables+8192+2048+8],0x2c0000
    jne fail_gpu
    mov dword [slot_current],1
    call kv_setup
    mov edi,256
    call kv_blocks_cover
    cmp qword [tables+12288],3<<20
    jne fail_gpu
    xor edi,edi
    call kv_release
    mov edi,513
    call kv_blocks_cover
    cmp dword [allocated],3
    jne fail_gpu
    cmp qword [tables+12288+8],1<<20
    jne fail_gpu
    cmp qword [tables+12288+16],2<<20
    jne fail_gpu
    mov edi,1
    call kv_release
    cmp qword [kv_nfree],3
    jne fail_gpu
    mov dword [slot_current],2
.admit:
    call kv_setup
    mov edi,512
    call kv_blocks_cover
    inc dword [slot_current]
    cmp dword [slot_current],16
    jb .admit
    cmp dword [allocated],28
    jne fail_gpu
    cmp qword [tables+15*12288+8],28<<20
    jne fail_gpu
    mov edi,15
    call kv_release
    mov dword [slot_current],0
    mov edi,512
    call kv_blocks_cover
    cmp qword [tables+8],28<<20
    jne fail_gpu
    cmp qword [tables+14*12288+8],26<<20
    jne fail_gpu
    cmp dword [allocated],28
    jne fail_gpu
    xor edi,edi
    jmp exit
fail_gpu:
usage_error:
    mov edi,1
exit:
    mov eax,60
    syscall
