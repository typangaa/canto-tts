//! CantoTTS Desktop App — Tauri v2 entry point with native `canto-tts-core` engine.

pub mod commands;
pub mod engine;
pub mod model;

/// Launches the Tauri desktop application.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(engine::AppEngine::default())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .setup(|app| {
            // Enable WebKitGTK media stream and handle permission requests on Linux.
            #[cfg(target_os = "linux")]
            {
                use tauri::Manager;
                use webkit2gtk::{PermissionRequestExt, SettingsExt, WebViewExt};

                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.with_webview(|webview| {
                        let webview_ptr = webview.inner();
                        if let Some(settings) = webview_ptr.settings() {
                            settings.set_enable_media_stream(true);
                            settings.set_enable_webrtc(true);
                        }
                        webview_ptr.connect_permission_request(|_webview, req| {
                            req.allow();
                            true
                        });
                    });
                }
            }

            #[cfg(not(target_os = "linux"))]
            let _ = app;

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_engine_status,
            commands::start_engine,
            commands::check_model_update,
            commands::apply_model_update,
            commands::get_hf_token,
            commands::set_hf_token,
            commands::phonemize,
            commands::save_reference_audio,
            commands::synthesize,
            commands::cancel_synthesis,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
