//! RealInput only. No caller-supplied executable, command line, or shell parsing.
use crate::local_router::{App, Request};
use crate::input::program_of;
use windows::Win32::Foundation::{HWND, LPARAM};
use windows::Win32::System::SystemInformation::GetSystemDirectoryW;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetForegroundWindow, IsIconic, IsWindowVisible, SW_RESTORE, SetForegroundWindow, ShowWindowAsync,
};
use windows::core::BOOL;

fn matches_app(hwnd: HWND, app: App) -> bool {
    let path = program_of(hwnd);
    path.rsplit_once('\\').is_some_and(|(_, file)| app.images.contains(&file))
}

pub fn active(app: App) -> bool {
    let hwnd = unsafe { GetForegroundWindow() };
    !hwnd.0.is_null() && matches_app(hwnd, app) && !unsafe { IsIconic(hwnd) }.as_bool()
}

struct Search {
    app: App,
    windows: Vec<HWND>,
}

unsafe extern "system" fn collect(hwnd: HWND, data: LPARAM) -> BOOL {
    // EnumWindows calls us synchronously while the stack-owned Search is alive.
    let search = unsafe { &mut *(data.0 as *mut Search) };
    if unsafe { IsWindowVisible(hwnd) }.as_bool() && matches_app(hwnd, search.app) {
        search.windows.push(hwnd);
    }
    BOOL(1)
}

/// Once attempted, verify rather than launch the same app again.
pub fn request(app: App, current: &dyn Fn() -> bool) -> Request {
    if active(app) { return Request::Attempted; }
    let mut search = Search { app, windows: vec![] };
    if unsafe { EnumWindows(Some(collect), LPARAM((&raw mut search) as isize)) }.is_err() {
        return Request::Missed;
    }
    match search.windows.as_slice() {
        [hwnd] if matches_app(*hwnd, app) && current() => unsafe {
            if IsIconic(*hwnd).as_bool() {
                let _ = ShowWindowAsync(*hwnd, SW_RESTORE);
            }
            // Windows may decline activation. The executor checks the resulting foreground.
            let _ = SetForegroundWindow(*hwnd);
            Request::Attempted
        },
        [] => {
            let Some(exe) = app.launch else { return Request::Missed };
            let mut buf = [0u16; 512];
            let n = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
            if n == 0 || n >= buf.len() { return Request::Missed; }
            let Ok(dir) = String::from_utf16(&buf[..n]) else { return Request::Missed };
            let path = std::path::Path::new(&dir).join(exe);
            if !path.is_file() || !current() { return Request::Missed; }
            match std::process::Command::new(path).spawn() {
                Ok(_) => Request::Attempted,
                Err(_) => Request::Refused,
            }
        }
        _ => Request::Missed,
    }
}
