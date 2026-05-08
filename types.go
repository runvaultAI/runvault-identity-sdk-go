// Package identitysdk provides RunVault agent identity verification for
// external Go services. It is a zero-dependency library: every primitive used
// (Ed25519, JSON, base64) comes from the Go standard library.
//
// # What problem does this solve?
//
// When a RunVault agent makes a request to your service, how do you know the
// request is genuine? The agent sends two headers:
//
//   - X-RV-Certificate: a RunVault CA-signed JSON certificate (base64-encoded)
//     containing the agent's Ed25519 public key and its authorised scopes.
//   - X-RV-Agent-JWT: a short-lived JWT signed by the agent's private key.
//
// This library lets you verify both in two calls. A valid certificate proves
// RunVault issued the credential. A valid JWT proves the caller holds the
// matching private key — i.e. it is the agent named in the certificate.
//
// # Verification flow
//
//	// Build once at startup — safe for concurrent use.
//	v, err := identitysdk.NewFromBase64(os.Getenv("RV_CA_PUBLIC_KEY"))
//
//	// On each inbound agent request:
//	cert, err   := v.VerifyCertificate(r.Header.Get("X-RV-Certificate"))
//	claims, err := v.VerifyAgentJWT(r.Header.Get("X-RV-Agent-JWT"), cert)
//
//	// Optional scope gate:
//	if !cert.HasScope("LLM") { ... }
//
//	// Use claims:
//	agentID := claims.AgentID
//	runID   := claims.RunID
//
// # Canonical JSON invariant
//
// The Python backend signs the certificate payload with:
//
//	json.dumps(payload, sort_keys=True, separators=(",", ":"))
//
// Go's encoding/json marshals map[string]any with keys in alphabetical order
// and no whitespace, producing byte-identical output. This library exploits
// that invariant to reconstruct the exact signing bytes without custom sort
// logic or external dependencies.
package identitysdk

import (
	"crypto/ed25519"
	"encoding/base64"
	"errors"
	"fmt"
)

// Sentinel errors. Use errors.Is for matching — callers must not compare by
// string, since some errors are wrapped with additional context.
var (
	// ErrCertExpired is returned when the certificate's expires_at is in the past.
	ErrCertExpired = errors.New("certificate has expired")

	// ErrCertInvalidSig is returned when the RunVault CA signature does not
	// verify against the certificate payload.
	ErrCertInvalidSig = errors.New("certificate CA signature is invalid")

	// ErrCertMalformed is returned when the certificate cannot be decoded:
	// bad base64, invalid JSON, or a missing required field.
	ErrCertMalformed = errors.New("certificate is malformed")

	// ErrJWTExpired is returned when the agent JWT's exp claim is in the past.
	ErrJWTExpired = errors.New("agent JWT has expired")

	// ErrJWTInvalidSig is returned when the JWT signature does not verify
	// against the agent public key embedded in the certificate.
	ErrJWTInvalidSig = errors.New("agent JWT signature is invalid")

	// ErrJWTWrongAudience is returned when the JWT aud claim is not
	// "runvault-proxy".
	ErrJWTWrongAudience = errors.New("agent JWT audience is not runvault-proxy")

	// ErrJWTMalformed is returned for any structural JWT error: wrong number of
	// parts, bad base64, invalid JSON, or missing required claims.
	ErrJWTMalformed = errors.New("agent JWT is malformed")
)

// Certificate is a decoded, CA-verified RunVault agent certificate.
//
// A certificate is issued by the RunVault backend when an agent first
// registers via the SDK. It embeds the agent's Ed25519 public key, which the
// agent uses to sign short-lived JWTs on every outbound request — proving it
// holds the matching private key.
//
// All timestamp strings are ISO-8601 / RFC 3339 with a UTC offset, for
// example "2026-05-07T12:00:00+00:00". Python's datetime.isoformat() may
// include microseconds; RFC3339Nano handles both forms.
type Certificate struct {
	// Version is the certificate schema version. Currently always 1.
	Version int `json:"version"`

	// SerialNumber is the UUID of the AgentCertificate database row that stores
	// this certificate. It is included in the signed payload so it cannot be
	// forged or replicated. The RunVault proxy uses it to check a certificate-
	// level revocation list — if the serial is blacklisted the request is
	// rejected even if the CA signature is valid.
	//
	// Empty on certificates issued before this field was introduced (pre-Phase-5).
	// Those certificates bypass serial-based revocation transparently.
	SerialNumber string `json:"serial_number"`

	// AgentID is the RunVault database UUID of the agent.
	AgentID string `json:"agent_id"`

	// ProjectID is the RunVault database UUID of the project the agent belongs to.
	ProjectID string `json:"project_id"`

	// IssuedBy is the issuer string. Always "RunVault".
	IssuedBy string `json:"issued_by"`

	// IssuedAt is the RFC 3339 timestamp at which the certificate was issued.
	IssuedAt string `json:"issued_at"`

	// ExpiresAt is the RFC 3339 timestamp after which the certificate must be
	// rejected. Certificates are currently valid for 90 days; this value may
	// change in future releases — verifiers MUST honour ExpiresAt rather than
	// hard-coding any assumption about the lifetime.
	ExpiresAt string `json:"expires_at"`

	// Scope is the sorted list of capability scopes the agent is authorised to
	// use. The RunVault backend sorts scopes before signing so that
	// ["LLM","COMMERCE"] and ["COMMERCE","LLM"] produce identical signed bytes.
	// Use HasScope to check for a specific scope.
	Scope []string `json:"scope"`

	// PublicKey is the base64 (standard encoding) raw 32-byte Ed25519 public
	// key generated for this agent at registration time. The agent holds the
	// corresponding private key and uses it to sign every JWT it sends.
	PublicKey string `json:"public_key"`

	// Signature is the base64 (standard encoding) 64-byte Ed25519 signature
	// produced by the RunVault CA private key over the canonical JSON payload
	// (all fields above, sorted, no whitespace, no signature field itself).
	Signature string `json:"signature"`
}

// HasScope reports whether the certificate grants the given capability scope.
// Comparison is case-sensitive. Defined scope values: "LLM", "COMMERCE", "TOOLS".
func (c *Certificate) HasScope(scope string) bool {
	for _, s := range c.Scope {
		if s == scope {
			return true
		}
	}
	return false
}

// AgentPublicKey decodes and returns the raw Ed25519 public key from the
// certificate's public_key field. The returned key is ready to pass to
// ed25519.Verify.
func (c *Certificate) AgentPublicKey() (ed25519.PublicKey, error) {
	b, err := base64.StdEncoding.DecodeString(c.PublicKey)
	if err != nil {
		return nil, fmt.Errorf("agent public key base64: %w", err)
	}
	if len(b) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("agent public key: got %d bytes, need %d", len(b), ed25519.PublicKeySize)
	}
	return ed25519.PublicKey(b), nil
}

// AgentClaims holds the validated claims extracted from a verified agent JWT.
// The values are safe to use for routing, audit logging, or rate-limiting once
// both VerifyCertificate and VerifyAgentJWT have returned without error.
type AgentClaims struct {
	// AgentID is the RunVault database UUID of the agent. Always non-empty.
	AgentID string

	// RunID is the UUID of the agent's current execution run. It may be empty
	// for Tier-1 (zero-friction) agents that do not use the RunVault SDK.
	RunID string

	// JTI is the JWT's unique identifier. Use it for replay detection if your
	// service requires it — store and reject any JTI seen more than once.
	JTI string
}
