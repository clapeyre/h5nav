use ratatui::style::{Color, Modifier, Style};

#[derive(Clone, Copy, Debug)]
pub struct Symbols {
    pub collapsed: &'static str,
    pub expanded: &'static str,
    pub soft_arrow: &'static str,
    pub ext_arrow: &'static str,
    pub bullet: &'static str,
    pub hline: &'static str,
}

impl Symbols {
    pub const UNICODE: Self = Self {
        collapsed: "▸",
        expanded: "▾",
        soft_arrow: "→",
        ext_arrow: "⇒",
        bullet: "·",
        hline: "─",
    };

    pub const ASCII: Self = Self {
        collapsed: ">",
        expanded: "v",
        soft_arrow: "->",
        ext_arrow: "=>",
        bullet: ".",
        hline: "-",
    };

    pub fn for_ascii(use_ascii: bool) -> Self {
        if use_ascii {
            Self::ASCII
        } else {
            Self::UNICODE
        }
    }
}

/// Adaptive 16-color ANSI theme with clean `NO_COLOR` monochrome fallback.
#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub header: Style,
    pub badge_ro: Style,
    pub badge_rw: Style,
    pub border_focused: Style,
    pub border_unfocused: Style,
    pub selected: Style,
    pub group: Style,
    pub dataset: Style,
    pub link: Style,
    pub dangling: Style,
    pub dim: Style,
    pub label: Style,
    pub value: Style,
    pub tab_active: Style,
    pub tab_inactive: Style,
    pub bar: Style,
    pub banner_bg: Style,
    pub error: Style,
    pub success: Style,
    pub warn: Style,
    pub footer_key: Style,
}

impl Theme {
    pub fn new(no_color: bool) -> Self {
        if no_color {
            Self {
                header: Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
                badge_ro: Style::default().add_modifier(Modifier::BOLD),
                badge_rw: Style::default().add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                border_focused: Style::default().add_modifier(Modifier::BOLD),
                border_unfocused: Style::default().add_modifier(Modifier::DIM),
                selected: Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD),
                group: Style::default().add_modifier(Modifier::BOLD),
                dataset: Style::default(),
                link: Style::default().add_modifier(Modifier::ITALIC),
                dangling: Style::default().add_modifier(Modifier::DIM | Modifier::ITALIC),
                dim: Style::default().add_modifier(Modifier::DIM),
                label: Style::default().add_modifier(Modifier::BOLD),
                value: Style::default(),
                tab_active: Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD),
                tab_inactive: Style::default().add_modifier(Modifier::DIM),
                bar: Style::default(),
                banner_bg: Style::default().add_modifier(Modifier::DIM),
                error: Style::default().add_modifier(Modifier::BOLD),
                success: Style::default().add_modifier(Modifier::BOLD),
                warn: Style::default().add_modifier(Modifier::BOLD),
                footer_key: Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
            }
        } else {
            Self {
                header: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
                badge_ro: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD),
                badge_rw: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
                border_focused: Style::default().fg(Color::Cyan),
                border_unfocused: Style::default().fg(Color::DarkGray),
                selected: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
                group: Style::default()
                    .fg(Color::Blue)
                    .add_modifier(Modifier::BOLD),
                dataset: Style::default().fg(Color::White),
                link: Style::default().fg(Color::Magenta),
                dangling: Style::default().fg(Color::Red),
                dim: Style::default().fg(Color::DarkGray),
                label: Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
                value: Style::default().fg(Color::White),
                tab_active: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
                tab_inactive: Style::default().fg(Color::Gray),
                bar: Style::default().fg(Color::Cyan),
                banner_bg: Style::default().fg(Color::Gray),
                error: Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                success: Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
                warn: Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
                footer_key: Style::default()
                    .fg(Color::Black)
                    .bg(Color::Gray)
                    .add_modifier(Modifier::BOLD),
            }
        }
    }
}
