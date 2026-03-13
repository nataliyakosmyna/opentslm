//! Build script for opentslm.
//!
//! Validates GPU feature / platform combinations.  When `--features vulkan`
//! is requested on macOS and the Vulkan SDK is absent, this script attempts
//! to **auto-install** the required components via Homebrew and writes
//! `VULKAN_SDK` to `.cargo/config.toml` so the next `cargo build` invocation
//! finds everything automatically — no manual `source setup-env.sh` required.
//!
//! ## Why two runs are needed
//!
//! Cargo resolves features and starts all build scripts in parallel *before*
//! any of them have finished.  `llama-cpp-sys-4`'s build script (which calls
//! CMake) is already running while ours installs the SDK.  The first run
//! always fails; the second run — now with `VULKAN_SDK` in the environment
//! via `.cargo/config.toml` — compiles successfully with no extra steps.

use std::{
    env, fs,
    path::PathBuf,
    process::{self, Command, Stdio},
};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=.cargo/config.toml");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=VK_ICD_FILENAMES");
    println!("cargo:rerun-if-env-changed=VK_LAYER_PATH");

    let feat_vulkan = env::var("CARGO_FEATURE_VULKAN").is_ok();
    let feat_cuda   = env::var("CARGO_FEATURE_CUDA").is_ok();
    // CARGO_CFG_TARGET_OS reflects the *target* OS, correct even when
    // cross-compiling.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // ── --features vulkan on macOS ────────────────────────────────────────────
    if feat_vulkan && target_os == "macos" {
        let vulkan_sdk = env::var("VULKAN_SDK").ok();
        let sdk_present = vulkan_sdk.is_some()
            || env::var("VK_ICD_FILENAMES").is_ok()
            || env::var("VK_LAYER_PATH").is_ok();

        if sdk_present {
            // SDK is present: emit the Homebrew lib path so `cargo:rustc-link-lib=vulkan`
            // (emitted by llama-cpp-sys-4) resolves against the right libvulkan.dylib.
            if let Some(sdk) = vulkan_sdk {
                println!("cargo:rustc-link-search=native={}/lib", sdk);
            }
        } else {
            // SDK is missing — attempt auto-install, then ask the user to re-run.
            install_vulkan_macos();
            // install_vulkan_macos() always exits.
        }
    }

    // ── --features cuda on macOS ──────────────────────────────────────────────
    if feat_cuda && target_os == "macos" {
        eprintln!();
        eprintln!("╔══════════════════════════════════════════════════════════════════╗");
        eprintln!("║  opentslm: --features cuda is not supported on macOS         ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Apple removed CUDA support in macOS 10.14 (Mojave).            ║");
        eprintln!("║  NVIDIA has not shipped macOS CUDA drivers since then.           ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Use the default Metal backend:                                  ║");
        eprintln!("║      cargo build --release                                      ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  For CUDA use Linux or Windows with an NVIDIA GPU.              ║");
        eprintln!("╚══════════════════════════════════════════════════════════════════╝");
        eprintln!();
        process::exit(1);
    }
}

// ── Homebrew Vulkan auto-installer ────────────────────────────────────────────

/// Installs Vulkan SDK components via Homebrew, writes `VULKAN_SDK` to
/// `.cargo/config.toml`, then exits with status 1 asking the user to re-run.
///
/// Never returns — always calls [`process::exit`].
fn install_vulkan_macos() -> ! {
    // Progress via cargo:warning= is shown by Cargo in real-time (not buffered).
    println!("cargo:warning=opentslm: --features vulkan: Vulkan SDK not found on macOS.");

    let Some(brew) = find_brew() else {
        // Homebrew not available — fall back to manual instructions.
        eprintln!();
        eprintln!("╔══════════════════════════════════════════════════════════════════╗");
        eprintln!("║  opentslm: --features vulkan on macOS requires MoltenVK      ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Homebrew was not found; cannot auto-install.                   ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Option A — install Homebrew then re-run (auto-installs):       ║");
        eprintln!("║    /bin/bash -c \"$(curl -fsSL                                   ║");
        eprintln!("║      https://raw.githubusercontent.com/Homebrew/install/HEAD/   ║");
        eprintln!("║      install.sh)\"                                               ║");
        eprintln!("║    cargo build --release --features vulkan                      ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Option B — LunarG Vulkan SDK:                                  ║");
        eprintln!("║    https://vulkan.lunarg.com/sdk/home#mac                       ║");
        eprintln!("║    source $HOME/VulkanSDK/<ver>/setup-env.sh                   ║");
        eprintln!("║    cargo build --release --features vulkan                      ║");
        eprintln!("║                                                                  ║");
        eprintln!("║  Option C — default Metal backend (no SDK needed):              ║");
        eprintln!("║    cargo build --release                                        ║");
        eprintln!("╚══════════════════════════════════════════════════════════════════╝");
        eprintln!();
        process::exit(1);
    };

    println!("cargo:warning=opentslm: installing Vulkan components via Homebrew…");

    // The four packages that together satisfy CMake's FindVulkan:
    //   molten-vk       → MoltenVK (Metal-backed Vulkan implementation for macOS)
    //   vulkan-headers  → vulkan/vulkan.h  (Vulkan_INCLUDE_DIR)
    //   vulkan-loader   → libvulkan.dylib  (Vulkan_LIBRARY)
    //   shaderc         → glslc            (GLSL→SPIR-V compiler, needed to compile shaders)
    //
    // All four live under `brew --prefix` (e.g. /opt/homebrew on Apple Silicon),
    // so setting VULKAN_SDK=<prefix> is enough for CMake's FindVulkan to resolve
    // headers, library, and glslc from one root.
    let packages = ["molten-vk", "vulkan-headers", "vulkan-loader", "shaderc"];

    for pkg in &packages {
        println!("cargo:warning=opentslm:   brew install {}…", pkg);

        let result = Command::new(&brew)
            .args(["install", pkg])
            // Suppress brew's own stdout/stderr so they don't contaminate Cargo's
            // cargo: directive stream.  Errors are reported below via eprintln!.
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output();

        match result {
            Ok(out) if out.status.success() => {
                println!("cargo:warning=opentslm:   ✓ {}", pkg);
            }
            Ok(out) => {
                eprintln!();
                eprintln!("  brew install {} failed:", pkg);
                eprintln!("{}", String::from_utf8_lossy(&out.stderr));
                eprintln!("  Fix the Homebrew error above, then re-run:");
                eprintln!("    cargo build --release --features vulkan");
                eprintln!();
                process::exit(1);
            }
            Err(e) => {
                eprintln!("  Failed to run brew: {}", e);
                process::exit(1);
            }
        }
    }

    // Determine the Homebrew prefix (typically /opt/homebrew on Apple Silicon,
    // /usr/local on Intel).  This becomes VULKAN_SDK.
    let prefix = Command::new(&brew)
        .arg("--prefix")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "/opt/homebrew".to_string());

    // Persist VULKAN_SDK into .cargo/config.toml.
    // Cargo reads [env] from this file before starting any build script, so the
    // next `cargo build` will have VULKAN_SDK set for llama-cpp-sys-4's CMake
    // invocation — no manual `source setup-env.sh` ever needed.
    write_cargo_config(&prefix);

    println!("cargo:warning=opentslm: ✓ Vulkan SDK installed to {}", prefix);
    println!("cargo:warning=opentslm: ✓ VULKAN_SDK written to .cargo/config.toml");
    println!("cargo:warning=opentslm: Re-run to finish: cargo build --release --features vulkan");

    eprintln!();
    eprintln!("  ╔══════════════════════════════════════════════════════════════════╗");
    eprintln!("  ║  Vulkan SDK installed!  Re-run to complete the build:           ║");
    eprintln!("  ║                                                                  ║");
    eprintln!("  ║    cargo build --release --features vulkan                      ║");
    eprintln!("  ║                                                                  ║");
    eprintln!("  ║  VULKAN_SDK={:<44}  ║", prefix);
    eprintln!("  ║  (persisted in .cargo/config.toml — no env setup needed later) ║");
    eprintln!("  ╚══════════════════════════════════════════════════════════════════╝");
    eprintln!();
    eprintln!("  (Ignore any CMake 'Could NOT find Vulkan' error above — that ran  ");
    eprintln!("   in parallel before installation completed.  It will not appear   ");
    eprintln!("   on the next run.)                                                 ");
    eprintln!();

    process::exit(1);
}

/// Returns the path to the `brew` executable, or `None` if Homebrew is not installed.
fn find_brew() -> Option<String> {
    // Standard install locations before falling back to PATH.
    for candidate in &["/opt/homebrew/bin/brew", "/usr/local/bin/brew"] {
        if std::path::Path::new(candidate).exists() {
            return Some(candidate.to_string());
        }
    }
    // PATH fallback.
    if Command::new("brew")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    {
        return Some("brew".to_string());
    }
    None
}

/// Writes `VULKAN_SDK = "<brew_prefix>"` to `.cargo/config.toml` in the
/// workspace root.
///
/// Cargo's `[env]` table sets environment variables for all build scripts in
/// the workspace.  By default (`force = false`) the value is only used when
/// the variable is **not already set** in the shell environment, so a manually
/// sourced `VULKAN_SDK` always takes precedence.
///
/// If an `[env]` table already exists in the file, the new key is inserted
/// into it.  If `VULKAN_SDK` is already present, the file is left unchanged.
fn write_cargo_config(brew_prefix: &str) {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR")
        .unwrap_or_else(|_| ".".to_string());
    let cargo_dir   = PathBuf::from(&manifest_dir).join(".cargo");
    let config_path = cargo_dir.join("config.toml");

    if let Err(e) = fs::create_dir_all(&cargo_dir) {
        eprintln!("  Warning: could not create .cargo/: {}", e);
        return;
    }

    let existing = fs::read_to_string(&config_path).unwrap_or_default();

    // Idempotent: do nothing if VULKAN_SDK is already present.
    if existing.contains("VULKAN_SDK") {
        return;
    }

    // If [env] already exists, insert the key right after the header.
    // Otherwise append a new [env] section at the end of the file.
    let new_content = if existing.contains("[env]") {
        existing.replacen(
            "[env]",
            &format!(
                "[env]\n# Auto-set by opentslm build.rs (brew install vulkan-*).\
                 \nVULKAN_SDK = \"{}\"",
                brew_prefix
            ),
            1,
        )
    } else {
        format!(
            "{}\n\
             # Auto-set by opentslm build.rs: Homebrew Vulkan SDK path.\n\
             # Used by CMake's FindVulkan when --features vulkan is passed on macOS.\n\
             # Add .cargo/config.toml to .gitignore if this path is machine-specific.\n\
             [env]\n\
             VULKAN_SDK = \"{}\"\n",
            existing.trim_end(),
            brew_prefix,
        )
    };

    if let Err(e) = fs::write(&config_path, new_content) {
        eprintln!("  Warning: could not write .cargo/config.toml: {}", e);
        eprintln!("  Add this manually, then re-run cargo build:");
        eprintln!("    [env]");
        eprintln!("    VULKAN_SDK = \"{}\"", brew_prefix);
    }
}
