; Prepare Q8_1 inputs and the common Q6_K head arguments.
    mov rdi,[snorm]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.k]
    call emit_decode_quant
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[logits]
    WEIGHT_VA 0x08,[lm_head]
    ARG64_AT 0x10,[imma_q]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.n]
    mov [args+0x18],ecx             ; M (vocab)
    mov ecx,[rax+tensor.k]
    mov [args+0x1c],ecx             ; K
    mov ecx,[rax+tensor.row]
    mov [args+0x20],ecx             ; row_stride
    mov dword [args+0x24],0
    ARG64_AT 0x28,[imma_sc]
    ARG64_AT 0x30,[logits]          ; scratch for the per-CTA winners
