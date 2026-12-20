; Link the real pipe parser and speculative state machine to an integer recurrence.
; The recurrence deliberately depends on every piece of restored state.
bits 64
default rel
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%include "tree_worker.inc"
section .data
is_qwen4: db 1
mtp_ready: db 0
max_seq: dq 80
vocab: dq 256
prefix_vram: dq 1
section .bss
text_ids: resd 80
position: resq 1
prefix_count: resq 1
prefix_head: resq 1
prefix_prev: resq 1
head_in: resq 1
ple_prev: resq 1
state: resq 1
snapshot: resq 1
section .text
global _start
_start: jmp tree_loop
prefix_init: ret
clear_state:
    xor eax,eax
    mov [position],rax
    mov [state],rax
    mov [ple_prev],rax
    mov [head_in],rax
    ret
prefix_transfer:
    mov eax,[state]
    test ebx,ebx
    jz .save
    mov eax,[snapshot]
    mov [state],eax
    ret
.save:
    mov [snapshot],eax
    ret
prefill_ids:
    lodsd
    mov edi,eax
    call decode_step_and_head
    dec edx
    jnz prefill_ids
    ret
decode_step_and_head:
    inc qword [position]
    add [state],edi
    add [head_in],edi
    mov eax,[state]
    add [ple_prev],eax
greedy_head:
    mov eax,[state]
    add eax,[position]
    add eax,[head_in]
    add eax,[ple_prev]
    movzx eax,al
    ret
fail_gpu:
usage_error:
    mov edi,23
    jmp quit
success:
    xor edi,edi
quit:
    mov eax,60
    syscall

; Run the real table upload, recurrent copy planner, and row-head loop on RAM.
; ssm = sum of cumulative sums, conv = PLE = cumulative sum. The two state
; families run as separate layers and must reuse the same scratch safely.
%include "host_tree.inc"
section .data
hdim: dq 256
hc_dim: dq 4
conv_bytes: dq 16
ssm_bytes: dq 32
nlinear: dq 2
cur_gdn_idx: dd 1
mtp_verify_snap: db 0
sR: dq rows
s_ple_hist: dq ple
state_ptrs: dq conv,ssm
qmd_pool: dq 0
section .bss
bar_page: resb 4096
copies: resb TREE_N*144
checkpoint: resb 240
rows: resb TREE_N*16
conv: resb 16
ssm: resb 32
ple: resb 144
winner: resd 1
target_pool: resq 1
section .text
alloc_checked:
    mov eax,copies
    test esi,esi
    jz .scratch
    mov eax,bar_page
.scratch:
    ret
emit_vram_copy:
    shl edx,2
stream_to_gpu:
    mov ecx,edx
    rep movsb
flush_graph:
    ret
emit_project_head:
    mov eax,[rdi]
    mov [winner],eax
    ret
emit_argmax_at:
    mov eax,[winner]
    mov [rdi],eax
    ret
forward:
    mov qword [prefix_vram],checkpoint
    mov eax,[state]
    mov [checkpoint+48],eax
    mov [checkpoint+96],eax
    mov [conv],eax
    mov [ple],eax
    mov eax,[ple_prev]
    mov [checkpoint+64],eax
    mov [ssm],eax
    xor r12d,r12d
.ple:
    xor edi,edi
    call tree_load
    mov eax,[text_ids+r12*4]
    add [ple],eax
    mov edx,r12d
    shl edx,4
    mov eax,[ple]
    mov [rows+rdx],eax
    xor edi,edi
    call tree_save
    inc r12d
    cmp r12d,[tree_header+4]
    jb .ple
    xor r12d,r12d
    mov r14d,state_ptrs
.gdn:
    mov edi,1
    call tree_load
    mov eax,[text_ids+r12*4]
    add [conv],eax
    ; Independently walk the uploaded KV rows. They must visit the
    ; same tokens as the recurrent state, ending at this node.
    mov ecx,r12d
    shl ecx,6
    mov r8d,[bar_page+rcx]
    mov r9d,[snapshot]
.ancestor:
    mov eax,[bar_page+rcx+r8*4+4]
    sub eax,[prefix_count]
    cmp eax,r12d
    ja usage_error
    add r9d,[text_ids+rax*4]
    dec r8d
    jns .ancestor
    cmp r9d,[conv]
    jne usage_error
    mov eax,[conv]
    mov edx,r12d
    shl edx,4
    cmp eax,[rows+rdx]
    jne usage_error
    add [ssm],eax
    add eax,eax
    add eax,[ssm]
    add eax,[prefix_count]
    mov ecx,r12d
    shl ecx,6
    add eax,[bar_page+rcx]
    inc eax
    movzx eax,al
    mov [rows+rdx],eax
    mov edi,1
    call tree_save
    inc r12d
    cmp r12d,[tree_header+4]
    jb .gdn
    mov dword [state],-1
    mov dword [ple_prev],-1
    mov dword [head_in],-1
    mov dword [position],-1
    ret
