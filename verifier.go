package identitysdk

import (
	"bytes"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

const (
	expectedAudience = "runvault-proxy"

	// expectedJWTAlg is the only signing algorithm accepted by VerifyAgentJWT.
	// The verifier already only performs Ed25519 verification — checking the
	// header explicitly is defence in depth against future refactors that
	// might branch on alg.
	expectedJWTAlg = "EdDSA"

	// expectedJWTTyp is the JWS `typ` header value the SDK emits. Strict
	// matching prevents typ-confusion attacks where an attacker substitutes
	// a different token type and hopes a downstream parser misinterprets it.
	expectedJWTTyp = "JWT"

	// defaultLeeway is the clock-skew tolerance applied to both certificate
	// expires_at and agent JWT exp checks. Without it, a few seconds of
	// drift between the agent's clock and the proxy's clock causes spurious
	// rejections — well-documented at scale by every JWT library that has
	// shipped without leeway and then added it. 30s matches Auth0, Okta,
	// and the JWT library defaults.
	defaultLeeway = 30 * time.Second
)

// Verifier holds the RunVault CA public key and exposes the two verification
// primitives external services need to authenticate RunVault agents.
//
// Create exactly one Verifier at startup with New or NewFromBase64, then share
// it across goroutines — it holds no mutable state and is safe for concurrent use.
type Verifier struct {
	caPublicKey ed25519.PublicKey
}

// New returns a Verifier that uses the given raw Ed25519 public key as the
// RunVault CA trust anchor. The key must be exactly 32 bytes.
//
// Use this constructor when you already have the key as bytes (e.g. from a
// secret manager that returns raw binary).
func New(caPubKey ed25519.PublicKey) (*Verifier, error) {
	if len(caPubKey) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("CA public key: got %d bytes, need %d",
			len(caPubKey), ed25519.PublicKeySize)
	}
	cp := make(ed25519.PublicKey, ed25519.PublicKeySize)
	copy(cp, caPubKey)
	return &Verifier{caPublicKey: cp}, nil
}

// NewFromBase64 returns a Verifier initialised with the CA public key decoded
// from a standard base64 string.
//
// This is the encoding used by RunVault's RV_CA_PUBLIC_KEY environment
// variable and is the most common constructor for production use:
//
//	v, err := identitysdk.NewFromBase64(os.Getenv("RV_CA_PUBLIC_KEY"))
func NewFromBase64(caPubKeyB64 string) (*Verifier, error) {
	b, err := base64.StdEncoding.DecodeString(caPubKeyB64)
	if err != nil {
		return nil, fmt.Errorf("CA public key base64: %w", err)
	}
	return New(ed25519.PublicKey(b))
}

// VerifyCertificate decodes a base64-encoded RunVault agent certificate,
// verifies the CA signature, and checks that the certificate has not expired.
// It returns the parsed Certificate on success.
//
// The certB64 argument is the raw value of the X-RV-Certificate request
// header: a standard base64 encoding of the certificate JSON blob.
//
// On success the returned *Certificate is safe to inspect and pass to
// VerifyAgentJWT. On failure one of the ErrCert* sentinel errors is returned
// (possibly wrapped with additional context — use errors.Is).
//
// # Signature verification detail
//
// The Python backend signs the certificate payload with:
//
//	json.dumps(payload_without_signature, sort_keys=True, separators=(",",":"))
//
// To reproduce the exact signing bytes in Go without any custom sort logic:
//
//  1. JSON-decode the full certificate into a map[string]any.
//  2. Extract and delete the "signature" key.
//  3. json.Marshal the remaining map — Go sorts map keys alphabetically and
//     emits compact JSON (no whitespace), matching Python's output byte-for-byte.
//  4. ed25519.Verify against the CA public key.
func (v *Verifier) VerifyCertificate(certB64 string) (*Certificate, error) {
	certJSON, err := base64.StdEncoding.DecodeString(certB64)
	if err != nil {
		return nil, fmt.Errorf("%w: base64: %w", ErrCertMalformed, err)
	}

	// Decode into a generic map so we can reconstruct the exact signing bytes
	// by deleting "signature" and re-marshaling. This avoids any risk of field
	// order differences between our struct tags and Python's sort order.
	var certMap map[string]any
	if err := json.Unmarshal(certJSON, &certMap); err != nil {
		return nil, fmt.Errorf("%w: JSON: %w", ErrCertMalformed, err)
	}

	sigB64, ok := certMap["signature"].(string)
	if !ok || sigB64 == "" {
		return nil, fmt.Errorf("%w: missing or empty signature field", ErrCertMalformed)
	}
	delete(certMap, "signature")

	// Reconstruct the canonical bytes the Python backend signed.
	//
	// encoding/json marshals map[string]any with keys in alphabetical order
	// and no whitespace — but it also HTML-escapes "<", ">", "&" to
	// "<", ">", "&" by default. Python's json.dumps does NOT
	// HTML-escape, so the byte streams diverge for any cert field that
	// contains one of those characters. Today's cert schema is all ASCII
	// alphanumeric+dashes (UUIDs, base64, ISO timestamps, scope tokens), so
	// the escape behaviour doesn't bite — but a future schema addition with
	// "<", ">", "&" in a value would silently break verification here while
	// the Python backend signs correctly.
	//
	// json.Encoder with SetEscapeHTML(false) matches Python's behaviour
	// byte-for-byte. The encoder appends a trailing newline that the bare
	// Marshal output does not have; we trim it to keep the canonical bytes
	// identical to the original signing input.
	//
	// Concrete key order for a version-1 cert:
	//   agent_id, expires_at, issued_at, issued_by, project_id,
	//   public_key, scope, serial_number, version
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(certMap); err != nil {
		return nil, fmt.Errorf("canonical re-encode: %w", err)
	}
	signingBytes := bytes.TrimRight(buf.Bytes(), "\n")

	sig, err := base64.StdEncoding.DecodeString(sigB64)
	if err != nil {
		return nil, fmt.Errorf("%w: signature base64: %w", ErrCertMalformed, err)
	}
	if !ed25519.Verify(v.caPublicKey, signingBytes, sig) {
		return nil, ErrCertInvalidSig
	}

	// Decode into the typed struct for convenient field access after the
	// signature check has already passed.
	var cert Certificate
	if err := json.Unmarshal(certJSON, &cert); err != nil {
		return nil, fmt.Errorf("%w: struct decode: %w", ErrCertMalformed, err)
	}

	// Parse expiry. Python's datetime.isoformat() emits variable sub-second
	// precision (e.g. "+00:00" or microseconds); try RFC3339Nano first, then
	// plain RFC3339 as the fallback.
	expires, err := time.Parse(time.RFC3339Nano, cert.ExpiresAt)
	if err != nil {
		expires, err = time.Parse(time.RFC3339, cert.ExpiresAt)
		if err != nil {
			return nil, fmt.Errorf("%w: expires_at %q: %w", ErrCertMalformed, cert.ExpiresAt, err)
		}
	}
	// Apply clock-skew leeway: a cert that expired up to defaultLeeway ago
	// is still accepted. This absorbs minor clock drift between the agent's
	// host and the verifying service. 30 s is well below the typical
	// 90-day cert lifetime so it doesn't materially extend exposure if
	// a key leaks near expiry.
	if time.Now().UTC().After(expires.UTC().Add(defaultLeeway)) {
		return nil, ErrCertExpired
	}

	return &cert, nil
}

// VerifyAgentJWT verifies that the compact JWT string was signed by the
// Ed25519 private key whose public counterpart is embedded in cert. The JWT
// must be addressed to "runvault-proxy" and must not be expired.
//
// Always call VerifyCertificate first and pass the verified certificate. Using
// an unverified certificate as input would allow an attacker to supply their
// own public key and forge tokens.
//
// The jwtStr argument is the raw value of the X-RV-Agent-JWT request header.
//
// # JWT format
//
// RunVault agent JWTs are compact EdDSA tokens with the structure:
//
//	base64url({"alg":"EdDSA","typ":"JWT"}) + "." +
//	base64url({claims...})                + "." +
//	base64url(Ed25519_sign(privkey, header+"."+payload))
//
// All three parts use base64url encoding without padding characters.
//
// Claims verified by this function:
//
//	aud      must equal "runvault-proxy"
//	exp      must be in the future
//	agent_id must be non-empty (returned in AgentClaims.AgentID)
//
// Claims returned but not verified (caller's responsibility if needed):
//
//	run_id   returned in AgentClaims.RunID (may be empty for Tier-1 agents)
//	jti      returned in AgentClaims.JTI (for replay detection)
func (v *Verifier) VerifyAgentJWT(jwtStr string, cert *Certificate) (*AgentClaims, error) {
	parts := strings.Split(jwtStr, ".")
	if len(parts) != 3 {
		return nil, ErrJWTMalformed
	}

	// ── Header check (defence in depth against alg-confusion) ────────────────
	// The verifier itself only ever performs Ed25519 verification, so an
	// attacker substituting `{"alg":"none"}` or `{"alg":"HS256"}` already
	// fails because Ed25519.Verify rejects the resulting signature. The
	// explicit header check below makes that invariant visible and forms a
	// safety net against future refactors that might add other algorithms.
	headerJSON, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return nil, ErrJWTMalformed
	}
	var header struct {
		Alg string `json:"alg"`
		Typ string `json:"typ"`
	}
	if err := json.Unmarshal(headerJSON, &header); err != nil {
		return nil, ErrJWTMalformed
	}
	if header.Alg != expectedJWTAlg {
		return nil, fmt.Errorf("%w: alg=%q (expected %q)", ErrJWTMalformed, header.Alg, expectedJWTAlg)
	}
	// typ is optional in JWS, but the RunVault SDK always emits "JWT".
	// Accept missing for compatibility with any future SDK that drops it,
	// reject anything other than "JWT".
	if header.Typ != "" && header.Typ != expectedJWTTyp {
		return nil, fmt.Errorf("%w: typ=%q (expected %q or empty)", ErrJWTMalformed, header.Typ, expectedJWTTyp)
	}

	agentPubKey, err := cert.AgentPublicKey()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrJWTMalformed, err)
	}

	// The signing input is the ASCII string "header.payload" — exactly the two
	// base64url parts joined by a dot, as the RunVault SDK produced them.
	// Do NOT decode the parts before verifying; the signature covers the
	// encoded representation, not the decoded JSON.
	signingInput := parts[0] + "." + parts[1]

	sig, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil {
		return nil, ErrJWTMalformed
	}
	if !ed25519.Verify(agentPubKey, []byte(signingInput), sig) {
		return nil, ErrJWTInvalidSig
	}

	// Signature verified — now decode and validate the payload claims.
	payloadJSON, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return nil, ErrJWTMalformed
	}
	var payload map[string]any
	if err := json.Unmarshal(payloadJSON, &payload); err != nil {
		return nil, ErrJWTMalformed
	}

	aud, _ := payload["aud"].(string)
	if aud != expectedAudience {
		return nil, ErrJWTWrongAudience
	}

	// JSON numbers unmarshal into float64 when the target type is any.
	exp, ok := payload["exp"].(float64)
	if !ok {
		return nil, ErrJWTMalformed
	}
	// Apply clock-skew leeway: a JWT that expired up to defaultLeeway ago
	// is still accepted. JWT lifetime is 5 minutes; 30 s tolerance does not
	// meaningfully extend a captured token's blast radius, especially with
	// JTI replay protection in place at the proxy.
	if time.Now().Unix() > int64(exp)+int64(defaultLeeway.Seconds()) {
		return nil, ErrJWTExpired
	}

	agentID, _ := payload["agent_id"].(string)
	if agentID == "" {
		return nil, ErrJWTMalformed
	}
	runID, _ := payload["run_id"].(string)
	jti, _ := payload["jti"].(string)

	return &AgentClaims{
		AgentID: agentID,
		RunID:   runID,
		JTI:     jti,
	}, nil
}
