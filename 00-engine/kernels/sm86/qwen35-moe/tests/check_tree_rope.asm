%include "main.asm"
section .bss
alignb 16
packed_rope: resd TREE_N*256
solo_rope: resd 256
section .rodata
depths: db 0,1,2,1,2,3,0,1,2,3,4,1,3,4,5
section .text
global check_tree_rope
; Compare each uploaded row to a separate decode at its logical position.
check_tree_rope:
    mov edi,rope_freq
    mov ecx,128
    mov eax,0x3e800000
.freq:
    stosd
    add eax,0x1000
    loop .freq
    xor ecx,ecx
.depth:
    movzx eax,byte [depths+rcx]
    mov edx,ecx
    shl edx,6
    mov [tree_paths+rdx],eax
    inc ecx
    cmp ecx,TREE_N
    jb .depth
    mov qword [rope_dim],64
.width:
    call precompute_rope_cache
    mov r12d,ROPE_CACHE_N-6
.position:
    mov [position],r12
    mov qword [batch],TREE_N
    mov qword [rope_va],packed_rope
    mov byte [tree_live],1
    call compute_rope_angles
    mov byte [tree_live],0
    mov qword [batch],1
    mov qword [rope_va],solo_rope
    xor r13d,r13d
    mov r14d,packed_rope
.row:
    movzx eax,byte [depths+r13]
    add rax,r12
    mov [position],rax
    call compute_rope_angles
    mov rsi,r14
    mov edi,solo_rope
    mov rcx,[rope_dim]
    repe cmpsd
    jne usage_error
    mov r14,rsi
    inc r13d
    cmp r13d,TREE_N
    jb .row
    add r12d,3
    cmp r12d,ROPE_CACHE_N+3
    jbe .position
    cmp qword [rope_dim],256
    mov qword [rope_dim],256
    jne .width
    jmp success
