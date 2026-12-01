#include "llama-bank.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"

// 1 (the input of the last pass) + the cross-depth blocks of the pass below + 1 (its output)
uint32_t llama_bank_slots(const llama_context & ctx) {
    const auto & hparams = llama_get_model(&ctx)->hparams;
    if (hparams.n_loop_phys == 0 || hparams.attn_res_block_size == 0) {
        return 0;
    }

    // a pass pushes one block at each residual-block boundary of the core, and the graph resets the
    // block list to the prelude blocks at the start of every pass: bank = blocks[prelude + 1:]
    const uint32_t n_blocks = (hparams.n_loop_end - hparams.n_loop_start) / hparams.attn_res_block_size;

    return n_blocks + 1;
}

llama_bank * llama_bank_create(llama_context & ctx, uint32_t n_cap, ggml_type type) {
    const auto & hparams = llama_get_model(&ctx)->hparams;

    const uint32_t n_slot = llama_bank_slots(ctx);
    if (n_slot == 0) {
        LLAMA_LOG_WARN("%s: the model has no looped core\n", __func__);
        return nullptr;
    }
    if (n_cap == 0) {
        return nullptr;
    }

    auto * bank = new llama_bank();

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*(n_slot + 2),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    bank->ctx.reset(ggml_init(params));
    if (!bank->ctx) {
        LLAMA_LOG_ERROR("%s: failed to create the bank context\n", __func__);
        delete bank;
        return nullptr;
    }

    bank->data.resize(n_slot);
    for (uint32_t slot = 0; slot < n_slot; ++slot) {
        bank->data[slot] = ggml_new_tensor_2d(bank->ctx.get(), type, hparams.n_embd, n_cap);
        ggml_format_name(bank->data[slot], "llama_bank_slot%u", slot);
    }

    auto * dev  = llama_get_model(&ctx)->dev_output();
    auto * buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

    bank->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(bank->ctx.get(), buft));
    if (!bank->buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB for the bank\n", __func__,
                (double) ggml_nbytes(bank->data[0])*n_slot/1024.0/1024.0);
        delete bank;
        return nullptr;
    }

    bank->n_slot = n_slot;
    bank->n_embd = hparams.n_embd;
    bank->n_cap  = n_cap;

    ggml_backend_buffer_clear(bank->buf.get(), 0);

    LLAMA_LOG_INFO("%s: %s bank size = %8.2f MiB (%u positions, %u slots, %s, %.2f KiB/token)\n", __func__,
            ggml_backend_buffer_name(bank->buf.get()), (double) ggml_nbytes(bank->data[0])*n_slot/1024.0/1024.0,
            n_cap, n_slot, ggml_type_name(type),
            (double) ggml_nbytes(bank->data[0])*n_slot/n_cap/1024.0);

    return bank;
}

void llama_bank_destroy(llama_bank * bank) {
    delete bank;
}
