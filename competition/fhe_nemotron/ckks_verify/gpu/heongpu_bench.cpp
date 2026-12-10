// Times the CKKS primitives the ckks_verify circuits are made of on one NVIDIA GPU with HEonGPU:
// regular bootstrapping (N = 2^16, 128-bit preset), and at the level a bootstrap returns,
// plaintext encode, plaintext-ciphertext multiply, ciphertext multiply + relinearize + rescale,
// rotation and addition. Prints one JSON object (medians in milliseconds).
#include <heongpu/heongpu.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

constexpr auto S = heongpu::Scheme::CKKS;

template <class Prepare, class Op>
double median_ms(int reps, Prepare prepare, Op op)
{
    std::vector<float> times;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < reps; i++)
    {
        prepare();
        cudaDeviceSynchronize();
        cudaEventRecord(start);
        op();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        times.push_back(ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char* argv[])
{
    const int usable = argc > 1 ? std::atoi(argv[1]) : 12;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    const int boot_reps = argc > 3 ? std::atoi(argv[3]) : 5;

    heongpu::CKKSBootstrappingPreset preset =
        heongpu::CKKSBootstrappingPreset::regular(usable);
    heongpu::HEContext<S> context =
        heongpu::GenHEContext<S>(heongpu::sec_level_type::sec128);
    preset.apply(context);
    context->generate();
    context->print_parameters();
    const double scale = preset.scale;

    heongpu::HEKeyGenerator<S> keygen(context);
    heongpu::Secretkey<S> secret_key(context, preset.secret_key_hamming_weight);
    keygen.generate_secret_key(secret_key);
    heongpu::Publickey<S> public_key(context);
    keygen.generate_public_key(public_key, secret_key);
    heongpu::Relinkey<S> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);
    std::vector<int> shifts = {1};
    heongpu::Galoiskey<S> galois_key(context, shifts);
    keygen.generate_galois_key(galois_key, secret_key);

    heongpu::HEEncoder<S> encoder(context);
    heongpu::HEEncryptor<S> encryptor(context, public_key);
    heongpu::HEDecryptor<S> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<S> operators(context, encoder);
    operators.generate_bootstrapping_params(preset);
    heongpu::CKKSBootstrappingKeys boot_keys = keygen.bootstrapping_keys(
        secret_key, operators.bootstrapping_key_indices(),
        preset.sparse_secret_key_hamming_weight);

    const int slots = preset.poly_modulus_degree / 2;
    std::vector<double> msg(slots);
    for (int i = 0; i < slots; i++)
        msg[i] = 0.5 * std::sin(0.001 * i);
    heongpu::Plaintext<S> P(context);
    encoder.encode(P, msg, scale);
    heongpu::Ciphertext<S> C(context);
    encryptor.encrypt(C, P);

    heongpu::Ciphertext<S> W = operators.regular_bootstrapping(C, boot_keys);
    const double boot_ms = median_ms(
        boot_reps, [] {},
        [&] { heongpu::Ciphertext<S> out = operators.regular_bootstrapping(C, boot_keys); });

    heongpu::Plaintext<S> D(context);
    decryptor.decrypt(D, W);
    std::vector<double> got;
    encoder.decode(got, D);
    double boot_err = 0;
    for (int i = 0; i < slots; i++)
        boot_err = std::max(boot_err, std::abs(got[i] - msg[i]));

    heongpu::Plaintext<S> PW(context);
    encoder.encode(PW, msg, scale);
    while (PW.depth() < W.depth())
        operators.mod_drop_inplace(PW);

    heongpu::Plaintext<S> Ptmp(context);
    const double encode_ms =
        median_ms(reps, [] {}, [&] { encoder.encode(Ptmp, msg, scale); });

    heongpu::Ciphertext<S> X(context);
    auto fresh = [&] { X = W; };
    const double ptmul_ms = median_ms(reps, fresh, [&] { operators.multiply_plain_inplace(X, PW); });
    const double ptmul_rescale_ms = median_ms(reps, fresh, [&] {
        operators.multiply_plain_inplace(X, PW);
        operators.rescale_inplace(X);
    });
    const double ctmul_relin_rescale_ms = median_ms(reps, fresh, [&] {
        operators.multiply_inplace(X, W);
        operators.relinearize_inplace(X, relin_key);
        operators.rescale_inplace(X);
    });
    const double rotate_ms = median_ms(reps, fresh, [&] { operators.rotate_inplace(X, galois_key, 1); });
    const double add_ms = median_ms(reps, fresh, [&] { operators.add_inplace(X, W); });

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "WS5_JSON {"
              << "\"gpu\":\"" << prop.name << "\","
              << "\"library\":\"HEonGPU\","
              << "\"preset\":\"regular(" << usable << ")\","
              << "\"log_n\":" << std::log2(preset.poly_modulus_degree) << ","
              << "\"slots\":" << slots << ","
              << "\"secret_hamming_weight\":" << preset.secret_key_hamming_weight << ","
              << "\"sparse_secret_hamming_weight\":" << preset.sparse_secret_key_hamming_weight << ","
              << "\"log_scale\":" << std::log2(scale) << ","
              << "\"bootstrap_output_level\":" << W.level() << ","
              << "\"bootstrap_ms\":" << boot_ms << ","
              << "\"bootstrap_max_abs_error\":" << boot_err << ","
              << "\"encode_ms\":" << encode_ms << ","
              << "\"ptmul_ms\":" << ptmul_ms << ","
              << "\"ptmul_rescale_ms\":" << ptmul_rescale_ms << ","
              << "\"ctmul_relin_rescale_ms\":" << ctmul_relin_rescale_ms << ","
              << "\"rotate_ms\":" << rotate_ms << ","
              << "\"add_ms\":" << add_ms << ","
              << "\"reps\":" << reps << ",\"boot_reps\":" << boot_reps << "}" << std::endl;
    return EXIT_SUCCESS;
}
