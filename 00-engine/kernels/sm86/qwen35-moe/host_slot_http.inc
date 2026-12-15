; --slot-http keeps the slot command header. BEGIN inserts a u32 limit
; before the prompt. Replies use ABI framing, with a slot or mask as ID.
section .rodata
slot_http_opt: db '--slot-http',0
section .text
slot_http_limit:
    mov edi,gen_count
    mov esi,4
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov eax,[gen_count]
    test eax,eax
    jz usage_error
    cmp eax,2048
    ja usage_error
    mov [gen_count],rax
    ret

slot_http_token:
    mov edi,eax
    call decode_token_piece
    mov ecx,[slot_current]
    mov edi,ABI_TOKEN
    call abi_send_frame
    test eax,eax
    js usage_error
    ret

; No scheduler admission yet. Report zero prompt tokens without disturbing
; the other slot or terminating the resident child.
slot_http_overflow:
    cmp byte [slots_on],2
    jne usage_error
    mov qword [processed],0
    jmp slot_done

slot_http_done:
    mov ecx,eax
    mov edi,ABI_ACK
    mov esi,processed
    xor edx,edx
    cmp dword [slot_req],1
    jne .send
    mov edx,4
.send:
    call abi_send_frame
    test eax,eax
    js usage_error
    jmp slot_read
