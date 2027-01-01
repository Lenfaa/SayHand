//! Whether a program has a window already. That is for us alone, to decide who may open it: the model is not told, it looks at the screen.
use crate::displays::spans_all;
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, TRUE};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
use windows::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW};
use windows::Win32::System::Threading::{OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GW_OWNER, GWL_EXSTYLE, GetClassNameW, GetWindow, GetWindowLongPtrW, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible, WS_EX_TOOLWINDOW,
};
use windows::core::{BOOL, HSTRING, PWSTR, w};

/// It has a window that is in the taskbar, also a minimized one. One that is only in the corner next to the clock has none: whoever wants it
/// opens it once more, and then it shows itself. Takes a few milliseconds.
pub fn has_window(name: &str) -> bool {
    let mut all: Vec<HWND> = vec![];
    let _ = unsafe { EnumWindows(Some(each), LPARAM(&raw mut all as isize)) };
    all.into_iter().filter(|&w| in_the_taskbar(w)).any(|w| {
        let title = text(|b| unsafe { GetWindowTextW(w, b) });
        is_called(&title, name) || says_of_itself(w).iter().any(|s| plain(s) == plain(name))
    })
}

unsafe extern "system" fn each(w: HWND, all: LPARAM) -> BOOL {
    unsafe { (*(all.0 as *mut Vec<HWND>)).push(w) };
    TRUE
}

fn text(read: impl FnOnce(&mut [u16]) -> i32) -> String {
    let mut b = [0u16; 512];
    let n = read(&mut b).max(0) as usize;
    String::from_utf16_lossy(&b[..n])
}

fn in_the_taskbar(w: HWND) -> bool {
    unsafe {
        let (mut cloaked, mut process) = (0u32, 0);
        // Windows keeps the windows of some programs that were closed long ago, and only hides them
        let _ = DwmGetWindowAttribute(w, DWMWA_CLOAKED, (&raw mut cloaked).cast(), size_of::<u32>() as u32);
        GetWindowThreadProcessId(w, Some(&mut process));
        let own = GetWindow(w, GW_OWNER).is_ok_and(|o| !o.is_invalid());
        let tool = GetWindowLongPtrW(w, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW.0 != 0;
        IsWindowVisible(w).as_bool() && cloaked == 0 && !own && !tool && process != std::process::id() && !spans_all(&text(|b| GetClassNameW(w, b)))
    }
}

/// Only letters and digits: Edge, for one, has an invisible character in its name.
fn plain(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Windows are called after their program, or after what is open in it and then after the program: "Something - Google Chrome".
fn is_called(title: &str, name: &str) -> bool {
    let last = [" - ", " – ", " — "].iter().fold(title, |t, by| t.rsplit(by).next().unwrap_or(t));
    let name = plain(name);
    !name.is_empty() && plain(last).ends_with(&name)
}

/// What the file of its program says about itself, for those whose windows are called after a song or a chat.
fn says_of_itself(w: HWND) -> Vec<String> {
    unsafe {
        let mut process = 0;
        GetWindowThreadProcessId(w, Some(&mut process));
        let Ok(p) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process) else { return vec![] };
        let (mut b, mut n) = ([0u16; 1024], 1024u32);
        let ok = QueryFullProcessImageNameW(p, PROCESS_NAME_WIN32, PWSTR(b.as_mut_ptr()), &mut n).is_ok();
        let _ = CloseHandle(p);
        let file = HSTRING::from_wide(&b[..if ok { n as usize } else { 0 }]);
        let mut data = vec![0u8; GetFileVersionInfoSizeW(&file, None) as usize];
        if data.is_empty() || GetFileVersionInfoW(&file, None, data.len() as u32, data.as_mut_ptr().cast()).is_err() {
            return vec![];
        }
        let find = |what: &HSTRING| {
            let (mut at, mut n) = (std::ptr::null_mut(), 0u32);
            (VerQueryValueW(data.as_ptr().cast(), what, &mut at, &mut n).as_bool() && !at.is_null() && n > 0).then_some((at.cast::<u16>(), n as usize))
        };
        // in which language it does
        let Some((lang, _)) = find(&HSTRING::from_wide(w!("\\VarFileInfo\\Translation").as_wide())).filter(|l| l.1 >= 4) else { return vec![] };
        let (a, b) = (lang.read_unaligned(), lang.add(1).read_unaligned());
        let said = ["FileDescription", "ProductName"].map(|k| find(&HSTRING::from(format!("\\StringFileInfo\\{a:04x}{b:04x}\\{k}"))));
        said.into_iter().flatten().map(|(at, n)| String::from_utf16_lossy(std::slice::from_raw_parts(at, n)).trim_end_matches('\0').to_string()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_is_called_after_its_program() {
        for (title, name) in [
            ("微信", "微信"), ("新标签页 - Google Chrome", "Google Chrome"), ("新标签页 - Google Chrome", "chrome"), ("a - b – Mozilla Firefox", "Firefox"),
            ("新标签页 - 个人 - Microsoft\u{200b} Edge", "Microsoft Edge"), ("计算器", "计算器"), ("main.rs - x - Visual Studio Code", "Visual Studio Code"),
        ] {
            assert!(is_called(title, name), "{title} {name}");
        }
        for (title, name) in [("微信公众号怎么用 - Google Chrome", "微信"), ("Google Chrome 下载.txt - Notepad", "Google Chrome"), ("", "微信"), ("微信", ""), ("a", "- -")] {
            assert!(!is_called(title, name), "{title} {name}");
        }
    }

    /// Only looks, and says nothing about which ones there are.
    #[test]
    fn the_programs_of_this_pc_are_found_and_it_takes_no_time() {
        let mut all: Vec<HWND> = vec![];
        let _ = unsafe { EnumWindows(Some(each), LPARAM(&raw mut all as isize)) };
        let there: Vec<Vec<String>> = all.into_iter().filter(|&w| in_the_taskbar(w)).map(says_of_itself).collect();
        // one of them may be closed meanwhile
        let found = there.iter().filter(|names| names.iter().any(|n| !plain(n).is_empty() && has_window(n))).count();
        let t = std::time::Instant::now();
        assert!((0..5).all(|_| !has_window("a program that nobody has 7391")));
        let ms = t.elapsed().as_secs_f64() * 200.0;
        println!("{} windows, {found} found again, {ms:.1} ms", there.len());
        assert!((there.is_empty() || found > 0) && ms < 100.0);
    }
}
