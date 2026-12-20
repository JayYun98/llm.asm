; The table and winners share one BAR page. Reuse a single scratch arena
; layer by layer: no copies for linear edges or leaves.
section .bss
alignb 8
tree_path_va: resq 1
tree_scratch: resq 1
tree_rope_rows: resq TREE_N
tree_live: resb 1

section .text
tree_verify_batch:
    cmp qword [tree_path_va],0
    jne .paths
    mov edi,4096
    mov esi,2|16
    call alloc_checked
    mov [tree_path_va],rax
.paths:
    cmp dword [tree_forks],0
    je .forward
    cmp qword [tree_scratch],0
    jne .forward
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rax,[hc_dim],36
    cmp rdi,rax
    cmovb rdi,rax
    imul rdi,TREE_N
    xor esi,esi
    call alloc_checked
    mov [tree_scratch],rax
.forward:
    mov rdi,[tree_path_va]
    mov esi,tree_paths
    mov edx,[tree_header+4]
    shl edx,6
    call stream_to_gpu
    mov byte [tree_live],1
    mov byte [mtp_verify_snap],1
    mov esi,text_ids
    mov edx,[tree_header+4]
    call forward
    mov byte [mtp_verify_snap],0
    mov byte [tree_live],0
    ; All HC rows survive projection. Emit every winner before the one fence.
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
.head:
    imul rdi,[hc_dim],4
    imul rdi,r12
    add rdi,[sR]
    call emit_project_head
    mov rdi,[tree_path_va]
    lea rdi,[rdi+1024+r12*4]
    call emit_argmax_at
    inc r12d
    cmp r12d,[tree_header+4]
    jb .head
    call flush_graph
    mov rsi,[tree_path_va]
    add rsi,1024
    mov edi,tree_scores
    mov ecx,[tree_header+4]
    rep movsd
    ret

; R12 = node, R14 = state_ptrs entry for GDN. EDI = 0 PLE, 1 GDN.
; On entry, the live state belongs to the preceding node (or the prefix).
tree_load:
    movsxd rdx,dword [tree_parent+r12*4]
    lea rax,[rdx+1]
    cmp rax,r12
    je tree_skip
    xor esi,esi
    jmp tree_state
tree_save:
    bt [tree_forks],r12d
    jnc tree_skip
    mov rdx,r12
    mov esi,1
tree_state:
    push rbx
    push rbp
    mov ebx,esi
    mov rbp,[conv_bytes]
    add rbp,[ssm_bytes]
    test edi,edi
    jnz .gdn
    imul rcx,[hc_dim],36
    test rdx,rdx
    js .ple_prefix
    imul rdx,rcx
    add rdx,[tree_scratch]
    mov rbp,rdx
    jmp .ple_copy
.ple_prefix:
    imul rbp,[nlinear]
    add rbp,[prefix_vram]
.ple_copy:
    mov rdx,rcx
    mov rsi,[s_ple_hist]
    call .copy
    jmp .done
.gdn:
    test rdx,rdx
    js .gdn_prefix
    imul rbp,rdx
    add rbp,[tree_scratch]
    jmp .gdn_copy
.gdn_prefix:
    mov eax,[cur_gdn_idx]
    imul rbp,rax
    add rbp,[prefix_vram]
.gdn_copy:
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    call .copy
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    call .copy
.done:
    pop rbp
    pop rbx
    ret
.copy:
    mov rdi,rbp
    add rbp,rdx
    shr rdx,2
    test ebx,ebx
    jnz emit_vram_copy
    xchg rsi,rdi
    jmp emit_vram_copy
tree_skip:
    ret
