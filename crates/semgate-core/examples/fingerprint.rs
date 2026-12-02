//! Print the fingerprint of a request body.
//!
//! ```text
//! cargo run -p semgate-core --example fingerprint -- chat request.json
//! cargo run -p semgate-core --example fingerprint -- responses request.json --tenant acme --scope support --read-only-tool lookup_order
//! ```
//!
//! Reads the body from standard input when no file is given.

use std::io::Read;
use std::process::ExitCode;

use semgate_core::{Api, Auth, NoConversationState, RoutePolicy, fingerprint_request};

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("error: {message}");
            eprintln!(
                "usage: fingerprint <chat|responses> [FILE] [--tenant T] [--scope S] [--read-only-tool NAME]..."
            );
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut args = std::env::args().skip(1);
    let api = match args.next().as_deref() {
        Some("chat") => Api::ChatCompletions,
        Some("responses") => Api::Responses,
        Some(other) => return Err(format!("unknown API `{other}`")),
        None => return Err("missing API".to_owned()),
    };

    let mut file = None;
    let mut tenant = "default".to_owned();
    let mut scope = "default".to_owned();
    let mut tools = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or(format!("{flag} needs a value"));
        match arg.as_str() {
            "--tenant" => tenant = value("--tenant")?,
            "--scope" => scope = value("--scope")?,
            "--read-only-tool" => tools.push(value("--read-only-tool")?),
            _ if file.is_none() && !arg.starts_with("--") => file = Some(arg),
            _ => return Err(format!("unexpected argument `{arg}`")),
        }
    }

    let body = match file {
        Some(path) => std::fs::read(&path).map_err(|e| format!("cannot read {path}: {e}"))?,
        None => {
            let mut body = Vec::new();
            std::io::stdin()
                .read_to_end(&mut body)
                .map_err(|e| format!("cannot read stdin: {e}"))?;
            body
        }
    };

    let auth = Auth::new(tenant, scope);
    let policy = RoutePolicy::with_read_only_tools(tools);
    match fingerprint_request(api, &auth, &body, &policy, &NoConversationState) {
        Ok(fp) => {
            println!("context      {}", fp.context);
            println!("query_key    {}", fp.query_key);
            println!("query        {:?}", fp.request.query);
            println!("temperature  {}", fp.request.temperature.as_str());
            match fp.request.output_limit {
                Some(limit) => println!("output_limit {limit}"),
                None => println!("output_limit none"),
            }
            println!(
                "canonical    {}",
                String::from_utf8_lossy(&fp.request.context)
            );
            Ok(ExitCode::SUCCESS)
        }
        Err(reason) => {
            println!("not_cacheable {reason}");
            Ok(ExitCode::from(1))
        }
    }
}
