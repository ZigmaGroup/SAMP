// Shamir resharing of OpenFHE BFV secret keys for t-of-n threshold decryption.
//
// Python extension module ``samp_bfv_shamir``. Every function takes and
// returns binary-serialized OpenFHE private keys (the format of
// ``openfhe.Serialize(key, BINARY)``), so it works next to openfhe-python
// without sharing C++ types across modules.
//
//   share(key, points, threshold)      Shamir shares of the key element over
//                                      R_Q, one per evaluation point
//   add(keys)                          sum of key elements (share aggregation)
//   lagrange_scale(key, point, points) lambda_point^S * key, S = points
//   lagrange_coefficients(key, point, points), moduli(key)   for tests
//
// Sharing is our own (not ShareKeys), so any 1 <= t <= n is allowed. The
// polynomial f(X) = s + a_1 X + ... + a_{t-1} X^{t-1} has coefficients a_k
// uniform in R_Q, sampled per RNS tower with OpenFHE's discrete uniform
// generator. Every operation is linear and evaluated tower by tower, so it
// works on the NTT (evaluation) representation the key element is stored in.
// Lagrange coefficients for evaluation at 0,
//   lambda_j^S = prod_{i in S, i != j} i / (i - j)  (mod q_k),
// exist because every point is nonzero, distinct, and below every q_k.

#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/bfvrns/bfvrns-ser.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace lbcrypto;

namespace {

PrivateKey<DCRTPoly> LoadKey(const py::bytes& data) {
    std::string raw = data;
    if (raw.empty())
        throw std::invalid_argument("empty serialized private key");
    std::istringstream stream(raw, std::ios::binary);
    PrivateKey<DCRTPoly> key;
    try {
        Serial::Deserialize(key, stream, SerType::BINARY);
    }
    catch (const std::exception& error) {
        throw std::invalid_argument(std::string("cannot deserialize private key: ") + error.what());
    }
    if (!key || !key->GetCryptoContext())
        throw std::invalid_argument("serialized private key has no crypto context");
    return key;
}

py::bytes StoreKey(const PrivateKey<DCRTPoly>& key) {
    std::ostringstream stream(std::ios::binary);
    Serial::Serialize(key, stream, SerType::BINARY);
    const std::string out = stream.str();
    return py::bytes(out.data(), out.size());
}

PrivateKey<DCRTPoly> WithElement(const PrivateKey<DCRTPoly>& like, DCRTPoly element) {
    auto key = std::make_shared<PrivateKeyImpl<DCRTPoly>>(like->GetCryptoContext());
    key->SetKeyTag(like->GetKeyTag());
    element.SetFormat(Format::EVALUATION);
    key->SetPrivateElement(std::move(element));
    return key;
}

std::vector<NativeInteger> Moduli(const DCRTPoly& element) {
    std::vector<NativeInteger> result;
    for (const auto& tower : element.GetParams()->GetParams())
        result.push_back(tower->GetModulus());
    return result;
}

void CheckPoints(const std::vector<uint64_t>& points, const std::vector<NativeInteger>& moduli) {
    if (points.empty())
        throw std::invalid_argument("at least one evaluation point is required");
    std::set<uint64_t> seen;
    for (auto point : points) {
        if (point == 0)
            throw std::invalid_argument("evaluation point 0 would reveal the secret");
        if (!seen.insert(point).second)
            throw std::invalid_argument("duplicate evaluation point");
        for (const auto& q : moduli) {
            if (NativeInteger(point) >= q)
                throw std::invalid_argument("evaluation point is not below every RNS modulus");
        }
    }
}

std::vector<NativeInteger> Lagrange(uint64_t point, const std::vector<uint64_t>& points,
                                    const std::vector<NativeInteger>& moduli) {
    CheckPoints(points, moduli);
    bool member = false;
    for (auto value : points)
        member = member || value == point;
    if (!member)
        throw std::invalid_argument("point is not a member of the decryption set");
    std::vector<NativeInteger> result;
    for (const auto& q : moduli) {
        NativeInteger lambda(1);
        for (auto other : points) {
            if (other == point)
                continue;
            NativeInteger numerator(other);
            NativeInteger denominator =
                other > point ? NativeInteger(other - point) : q - NativeInteger(point - other);
            lambda = lambda.ModMul(numerator.ModMul(denominator.ModInverse(q), q), q);
        }
        result.push_back(lambda);
    }
    return result;
}

std::map<uint64_t, py::bytes> Share(const py::bytes& key_bytes, const std::vector<uint64_t>& points,
                                    uint32_t threshold) {
    auto key = LoadKey(key_bytes);
    DCRTPoly secret = key->GetPrivateElement();
    secret.SetFormat(Format::EVALUATION);
    const auto moduli = Moduli(secret);
    CheckPoints(points, moduli);
    if (threshold < 1 || threshold > points.size())
        throw std::invalid_argument("threshold must satisfy 1 <= t <= number of points");

    std::vector<DCRTPoly> coefficients{secret};
    DCRTPoly::DugType dug;
    for (uint32_t k = 1; k < threshold; ++k)
        coefficients.emplace_back(dug, secret.GetParams(), Format::EVALUATION);

    std::map<uint64_t, py::bytes> shares;
    for (auto point : points) {
        const std::vector<NativeInteger> x(moduli.size(), NativeInteger(point));
        DCRTPoly value = coefficients.back();
        for (size_t k = coefficients.size() - 1; k-- > 0;)
            value = value.Times(x) + coefficients[k];  // Horner, tower by tower
        shares.emplace(point, StoreKey(WithElement(key, std::move(value))));
    }
    return shares;
}

py::bytes Add(const std::vector<py::bytes>& keys) {
    if (keys.empty())
        throw std::invalid_argument("at least one key share is required");
    auto first = LoadKey(keys[0]);
    DCRTPoly total = first->GetPrivateElement();
    total.SetFormat(Format::EVALUATION);
    for (size_t index = 1; index < keys.size(); ++index) {
        auto key = LoadKey(keys[index]);
        if (key->GetCryptoContext() != first->GetCryptoContext())
            throw std::invalid_argument("key shares belong to different crypto contexts");
        DCRTPoly element = key->GetPrivateElement();
        element.SetFormat(Format::EVALUATION);
        if (Moduli(element) != Moduli(total))
            throw std::invalid_argument("key shares use different RNS moduli");
        total += element;
    }
    return StoreKey(WithElement(first, std::move(total)));
}

py::bytes LagrangeScale(const py::bytes& key_bytes, uint64_t point, const std::vector<uint64_t>& points) {
    auto key = LoadKey(key_bytes);
    DCRTPoly element = key->GetPrivateElement();
    element.SetFormat(Format::EVALUATION);
    return StoreKey(WithElement(key, element.Times(Lagrange(point, points, Moduli(element)))));
}

std::vector<std::string> ToDecimal(const std::vector<NativeInteger>& values) {
    std::vector<std::string> out;
    for (const auto& value : values)
        out.push_back(value.ToString());
    return out;
}

}  // namespace

PYBIND11_MODULE(samp_bfv_shamir, m) {
    m.doc() = "Shamir resharing and Lagrange scaling of OpenFHE BFV private keys";
    m.def("share", &Share, py::arg("key"), py::arg("points"), py::arg("threshold"));
    m.def("add", &Add, py::arg("keys"));
    m.def("lagrange_scale", &LagrangeScale, py::arg("key"), py::arg("point"), py::arg("points"));
    m.def(
        "lagrange_coefficients",
        [](const py::bytes& key, uint64_t point, const std::vector<uint64_t>& points) {
            auto loaded = LoadKey(key);
            return ToDecimal(Lagrange(point, points, Moduli(loaded->GetPrivateElement())));
        },
        py::arg("key"), py::arg("point"), py::arg("points"));
    m.def(
        "moduli",
        [](const py::bytes& key) { return ToDecimal(Moduli(LoadKey(key)->GetPrivateElement())); },
        py::arg("key"));
}
