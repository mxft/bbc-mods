use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use windows_sys::Win32::Foundation::{POINT, RECT};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetClientRect, GetForegroundWindow, GetWindowThreadProcessId,
};

const WIDTH: usize = 160;
const HEIGHT: usize = 48;
const THRESHOLD: u32 = 250;

pub struct Watcher(Arc<AtomicBool>);

impl Watcher {
    pub fn start() -> Self {
        let eligible = Arc::new(AtomicBool::new(false));
        let session = Arc::downgrade(&eligible);
        let result = std::thread::Builder::new().name("vip-cash".into()).spawn(move || {
            let mut last = None;
            let mut misses = 0;
            while session.strong_count() > 0 {
                let current = sample();
                if let Some(value) = current.filter(|_| current != last) {
                    tracing::info!("intimacy[club-patron]: VIP stack=${value}");
                }
                if qualifies(last, current) {
                    if let Some(flag) = session.upgrade() {
                        flag.store(true, Ordering::Release);
                    }
                    break;
                }
                misses = if current.is_none() { misses + 1 } else { 0 };
                if misses == 25 {
                    tracing::info!("intimacy[club-patron]: VIP cash HUD not readable for 5s");
                }
                last = current;
                std::thread::sleep(Duration::from_millis(200));
            }
        });
        if let Err(e) = result {
            tracing::warn!("intimacy[club-patron]: failed to start VIP stack watcher: {e}");
        }
        Self(eligible)
    }

    pub fn eligible(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

fn qualifies(last: Option<u32>, current: Option<u32>) -> bool {
    matches!((last, current), (Some(a), Some(b)) if a <= THRESHOLD && b <= a)
}

// Only copy the cash counter from the foreground game, scaled to the 1440p HUD grid.
fn sample() -> Option<u32> {
    unsafe {
        let hwnd = GetForegroundWindow();
        let mut pid = 0;
        let mut rect = RECT::default();
        let mut origin = POINT::default();
        GetWindowThreadProcessId(hwnd, &mut pid);
        if pid != GetCurrentProcessId() || GetClientRect(hwnd, &mut rect) == 0
            || rect.bottom < 720 || rect.right < 960 || ClientToScreen(hwnd, &mut origin) == 0
        {
            return None;
        }
        let scale = |p: i32| (p * rect.bottom + 720) / 1440;
        let screen = GetDC(null_mut());
        if screen.is_null() {
            return None;
        }
        let dc = CreateCompatibleDC(screen);
        let mut info = BITMAPINFO::default();
        info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
        info.bmiHeader.biWidth = WIDTH as i32;
        info.bmiHeader.biHeight = -(HEIGHT as i32);
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        let mut bits = null_mut();
        let bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        let mut result = None;
        if !dc.is_null() && !bitmap.is_null() && !bits.is_null() {
            let old = SelectObject(dc, bitmap);
            SetStretchBltMode(dc, COLORONCOLOR);
            if !old.is_null() && GetForegroundWindow() == hwnd && StretchBlt(
                dc, 0, 0, WIDTH as i32, HEIGHT as i32, screen,
                origin.x + rect.right - scale(192), origin.y + scale(36),
                scale(WIDTH as i32), scale(HEIGHT as i32), SRCCOPY,
            ) != 0 && GdiFlush() != 0 {
                result = read_stack(std::slice::from_raw_parts(bits.cast(), WIDTH * HEIGHT * 4));
            }
            SelectObject(dc, old);
        }
        if !bitmap.is_null() {
            DeleteObject(bitmap);
        }
        if !dc.is_null() {
            DeleteDC(dc);
        }
        ReleaseDC(null_mut(), screen);
        result
    }
}

fn read_stack(bgra: &[u8]) -> Option<u32> {
    if bgra.len() != WIDTH * HEIGHT * 4 {
        return None;
    }
    let pixel = |x: usize, y: usize| &bgra[(y * WIDTH + x) * 4..][..3];
    let mut pink = 0;
    for y in 5..44 {
        for x in 105..150 {
            let p = pixel(x, y);
            if p[2] > 140 && p[2].saturating_sub(p[1]) > 60 && p[0].saturating_sub(p[1]) > 30 {
                pink += 1;
            }
        }
    }
    if pink < 150 {
        return None;
    }

    // Each octal digit encodes a row of three white strokes. The outer rows
    // distinguish the dollar sign from a 5 in the same fixed-width font.
    const DIGITS: [u32; 10] = [
        0o75557, 0o62227, 0o71747, 0o71717, 0o55711,
        0o74717, 0o74757, 0o71224, 0o75757, 0o75717,
    ];
    let mut value = 0;
    for (place, x) in [71, 49, 27, 5].into_iter().enumerate() {
        let mut mask = 0;
        for y in [7, 12, 17, 23, 28, 34, 38] {
            for dx in [3, 9, 15] {
                let mut white = 0;
                for j in y - 1..=y + 1 {
                    for i in x + dx - 1..=x + dx + 1 {
                        if pixel(i, j).iter().all(|&c| c > 175) {
                            white += 1;
                        }
                    }
                }
                mask = (mask << 1) | u32::from(white >= 5);
            }
        }
        if mask == 0o2747172 {
            return (place > 0 && value <= 500).then_some(value);
        }
        let digit = DIGITS.iter().position(|&d| d == ((mask >> 3) & 0o77777))?;
        value += digit as u32 * 10u32.pow(place as u32);
    }
    None
}

#[test]
fn stack_threshold_needs_two_readings() {
    assert!(!qualifies(None, Some(250)));
    assert!(!qualifies(Some(251), Some(250)));
    assert!(qualifies(Some(250), Some(250)));
    assert!(qualifies(Some(249), Some(235)));
    assert!(!qualifies(Some(245), Some(500)));
    assert!(!qualifies(Some(240), None));
    assert_eq!(read_stack(&[0; WIDTH * HEIGHT * 4]), None);
}
#[test]
fn pink_stack_icon_and_dollar_prefix_required() {
    let mut image = vec![0u8; WIDTH * HEIGHT * 4];
    for (n, rows) in ["2747172", "0717470", "0747170", "0755570"].iter().enumerate() {
        for (row, y) in rows.bytes().zip([7, 12, 17, 23, 28, 34, 38]) {
            for (bit, dx) in [(4, 3), (2, 9), (1, 15)] {
                if (row - b'0') & bit != 0 {
                    for j in y - 1..=y + 1 {
                        let start = (j * WIDTH + 5 + 22 * n + dx - 1) * 4;
                        image[start..start + 12].fill(255);
                    }
                }
            }
        }
    }
    assert_eq!(read_stack(&image), None);
    for row in image.chunks_exact_mut(WIDTH * 4) {
        for p in row[110 * 4..120 * 4].chunks_exact_mut(4) {
            p.copy_from_slice(&[150, 50, 230, 255]);
        }
    }
    assert_eq!(read_stack(&image), Some(250));
    for row in image.chunks_exact_mut(WIDTH * 4) {
        row[..24 * 4].fill(0);
    }
    assert_eq!(read_stack(&image), None);
}
