use axum::body::Body;
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

#[derive(RustEmbed)]
#[folder = "../../ui/dist"]
struct StudioAssets;

fn is_api_namespace(path: &str) -> bool {
    matches!(path, "api" | "v1" | "mcp" | "health")
        || path.starts_with("api/")
        || path.starts_with("v1/")
        || path.starts_with("mcp/")
        || path.starts_with("health/")
}

fn asset_response(path: &str, bytes: Vec<u8>) -> Response {
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    if let Ok(ct) = HeaderValue::from_str(mime.as_ref()) {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    resp.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    let cache_ctrl = if path.starts_with("assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
    resp
}

pub async fn static_handler(method: Method, uri: Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');

    // Never mask unknown API, proxy, health, or MCP endpoints with SPA index.html
    if is_api_namespace(raw_path) {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({
                "error": { "code": "not_found", "message": format!("endpoint '/{raw_path}' not found") }
            })),
        )
            .into_response();
    }

    // Only GET/HEAD are valid for static assets and SPA routes
    if method != Method::GET && method != Method::HEAD {
        return (StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed").into_response();
    }

    // Defense-in-depth path traversal guard (especially important for debug disk reads on Windows)
    if raw_path.contains("..") || raw_path.contains('\\') || raw_path.contains('\0') {
        return (StatusCode::BAD_REQUEST, "Invalid Path").into_response();
    }

    let lookup = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    if let Some(content) = StudioAssets::get(lookup) {
        return asset_response(lookup, content.data.into_owned());
    }

    // SPA fallback for client-side routes whose last path segment has no file extension
    let last_seg = lookup.rsplit('/').next().unwrap_or("");
    if !last_seg.contains('.') {
        if let Some(index) = StudioAssets::get("index.html") {
            return asset_response("index.html", index.data.into_owned());
        }
    }

    (StatusCode::NOT_FOUND, "Not Found").into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn embedded_ui_routing_api_guards_methods_and_traversal() {
        let root = static_handler(Method::GET, "/".parse().unwrap()).await;
        assert_eq!(root.status(), StatusCode::OK);
        assert_eq!(
            root.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );

        let spa = static_handler(Method::GET, "/runs/v1.0/inspect".parse().unwrap()).await;
        assert_eq!(spa.status(), StatusCode::OK);

        // API / proxy / MCP / health namespaces MUST return 404 JSON, never index.html
        for bad in ["/api", "/api/v1/nope", "/v1", "/v1/unknown", "/mcp/extra", "/health/x"] {
            let r = static_handler(Method::GET, bad.parse().unwrap()).await;
            assert_eq!(r.status(), StatusCode::NOT_FOUND, "failed for {bad}");
        }

        // Non-GET/HEAD rejected with 405
        let post_spa = static_handler(Method::POST, "/nonexistent".parse().unwrap()).await;
        assert_eq!(post_spa.status(), StatusCode::METHOD_NOT_ALLOWED);

        // Path traversal rejected
        let trav = static_handler(Method::GET, "/../Cargo.toml".parse().unwrap()).await;
        assert_eq!(trav.status(), StatusCode::BAD_REQUEST);

        // Missing static file with extension returns 404
        let missing_js = static_handler(Method::GET, "/assets/does-not-exist.js".parse().unwrap()).await;
        assert_eq!(missing_js.status(), StatusCode::NOT_FOUND);
    }
}
