# Binance public-feed diagnostics

On December 5, 2026 the same host made three direct, TLS-verified connections to Binance's documented public endpoints. The REST request to `https://fapi.binance.com/fapi/v1/exchangeInfo` returned **451**. The complete response body was:

```json
{
  "code": 0,
  "msg": "Service unavailable from a restricted location according to 'b. Eligibility' in https://www.binance.com/en/terms. Please contact customer service if you believe you received this message in error."
}
```

The server identified itself as CloudFront; the response included `X-Cache: Error from cloudfront` and `X-Amz-Cf-Pop: JFK50-P4`. The verified TLS certificate named Binance Holdings Limited and used `*.binance.com`. This is consistent with a location policy applied at Binance's distribution edge. A POP identifies the serving edge; it does not establish the user's jurisdiction or identify the exact geolocation rule.

Both `wss://fstream.binance.com/market/stream?streams=ethusdt@aggTrade` and `wss://fstream.binance.com/public/stream?streams=ethusdt@depth@100ms` returned **101**, with a verified WebSocket accept value. This was a handshake diagnostic. Production validation requires up-to-date contract metadata, actual trade and mark messages, and a snapshot-synchronized L2 book. The packaged connector stopped at metadata verification and captured zero frames in its live acceptance run.

[Complete response headers, TLS evidence and bodies](../qualification/public-release/binance-endpoints.json) · [Workstation production check](../qualification/workstation-v1/public-feed.json)

In an exchange-permitted environment, repeat `packaging/release/check_public_endpoints.py --output endpoints.json` using Python and run the [bounded public-feed test](../packaging/workstation/qualify_live.py) with the installed workstation interpreter. Keep the two reports separate. Successful REST and WebSocket handshakes alone do not pass the stream test.
