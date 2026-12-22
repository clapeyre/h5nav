use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::hdf5::{ChildEntry, H5Handle, NodeKind};

#[derive(Clone, Debug)]
pub struct TreeRow {
    pub path: String,
    pub name: String,
    pub depth: usize,
    pub kind: NodeKind,
    pub is_expanded: bool,
    pub dtype: Option<String>,
    pub shape: Option<Vec<usize>>,
    pub child_count: Option<u64>,
}

pub struct TreeModel {
    children_cache: HashMap<String, Vec<ChildEntry>>,
    expanded: HashSet<String>,
    filter_query: String,
    rows: Vec<TreeRow>,
    selected: usize,
    scroll_offset: usize,
}

impl TreeModel {
    pub fn new(handle: &H5Handle) -> Result<Self> {
        let mut model = Self {
            children_cache: HashMap::new(),
            expanded: HashSet::new(),
            filter_query: String::new(),
            rows: Vec::new(),
            selected: 0,
            scroll_offset: 0,
        };
        model.expanded.insert("/".to_string());
        model.ensure_loaded(handle, "/")?;
        model.rebuild_rows();
        Ok(model)
    }

    pub fn filter_query(&self) -> &str {
        &self.filter_query
    }

    pub fn set_filter(&mut self, query: String) {
        self.filter_query = query;
        self.rebuild_rows();
        self.selected = 0;
        self.scroll_offset = 0;
    }

    pub fn clear_filter(&mut self) {
        if !self.filter_query.is_empty() {
            let current_path = self.selected_row().map(|r| r.path.clone());
            self.filter_query.clear();
            self.rebuild_rows();
            if let Some(p) = current_path {
                self.select_path(&p);
            }
        }
    }

    pub fn rows(&self) -> &[TreeRow] {
        &self.rows
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn scroll_offset(&self) -> usize {
        self.scroll_offset
    }

    pub fn selected_row(&self) -> Option<&TreeRow> {
        self.rows.get(self.selected)
    }

    pub fn cached_children(&self, group_path: &str) -> Option<&[ChildEntry]> {
        self.children_cache.get(group_path).map(|v| v.as_slice())
    }

    pub fn ensure_loaded(&mut self, handle: &H5Handle, group_path: &str) -> Result<()> {
        if !self.children_cache.contains_key(group_path) {
            let children = handle.list_children(group_path)?;
            self.children_cache.insert(group_path.to_string(), children);
        }
        Ok(())
    }

    pub fn reload_group(&mut self, handle: &H5Handle, group_path: &str) -> Result<()> {
        let children = handle.list_children(group_path)?;
        self.children_cache.insert(group_path.to_string(), children);
        let prev_path = self.selected_row().map(|r| r.path.clone());
        self.rebuild_rows();
        if let Some(p) = prev_path {
            self.select_path(&p);
        }
        self.clamp_selection();
        Ok(())
    }

    pub fn remove_node(&mut self, handle: &H5Handle, path: &str) -> Result<()> {
        self.children_cache.remove(path);
        self.expanded.remove(path);
        let prefix = format!("{}/", path.trim_end_matches('/'));
        self.children_cache.retain(|k, _| !k.starts_with(&prefix));
        self.expanded.retain(|k| !k.starts_with(&prefix));

        if let Some((parent, _)) = crate::format::split_h5_path(path) {
            let children = handle.list_children(&parent)?;
            self.children_cache.insert(parent, children);
        }
        self.rebuild_rows();
        self.clamp_selection();
        Ok(())
    }

    pub fn select_path(&mut self, path: &str) {
        if let Some(idx) = self.rows.iter().position(|r| r.path == path) {
            self.selected = idx;
        }
    }

    pub fn select_index(&mut self, idx: usize) {
        if !self.rows.is_empty() {
            self.selected = idx.min(self.rows.len() - 1);
        }
    }

    pub fn move_up(&mut self, n: usize) {
        self.selected = self.selected.saturating_sub(n);
    }

    pub fn move_down(&mut self, n: usize) {
        if !self.rows.is_empty() {
            self.selected = (self.selected + n).min(self.rows.len() - 1);
        }
    }

    pub fn top(&mut self) {
        self.selected = 0;
    }

    pub fn bottom(&mut self) {
        if !self.rows.is_empty() {
            self.selected = self.rows.len() - 1;
        }
    }

    pub fn ensure_visible(&mut self, viewport_height: usize) {
        if viewport_height == 0 {
            return;
        }
        if self.selected < self.scroll_offset {
            self.scroll_offset = self.selected;
        } else if self.selected >= self.scroll_offset + viewport_height {
            self.scroll_offset = self.selected + 1 - viewport_height;
        }
        let max_scroll = self.rows.len().saturating_sub(viewport_height);
        self.scroll_offset = self.scroll_offset.min(max_scroll);
    }

    pub fn expand_selected(&mut self, handle: &H5Handle) -> Result<bool> {
        let Some(row) = self.rows.get(self.selected).cloned() else {
            return Ok(false);
        };
        if row.kind != NodeKind::Group {
            return Ok(false);
        }
        if !self.expanded.contains(&row.path) {
            self.ensure_loaded(handle, &row.path)?;
            self.expanded.insert(row.path);
            self.rebuild_rows();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn toggle_selected(&mut self, handle: &H5Handle) -> Result<bool> {
        let Some(row) = self.rows.get(self.selected).cloned() else {
            return Ok(false);
        };
        if row.kind != NodeKind::Group {
            return Ok(false);
        }
        if self.expanded.contains(&row.path) {
            if row.path != "/" {
                self.expanded.remove(&row.path);
                self.rebuild_rows();
                return Ok(true);
            }
            return Ok(false);
        }
        self.ensure_loaded(handle, &row.path)?;
        self.expanded.insert(row.path);
        self.rebuild_rows();
        Ok(true)
    }

    pub fn collapse_or_parent(&mut self) -> bool {
        let Some(row) = self.rows.get(self.selected).cloned() else {
            return false;
        };
        if row.kind == NodeKind::Group && row.is_expanded && row.path != "/" {
            self.expanded.remove(&row.path);
            self.rebuild_rows();
            return true;
        }
        if let Some((parent, _)) = crate::format::split_h5_path(&row.path)
            && let Some(idx) = self.rows.iter().position(|r| r.path == parent)
        {
            self.selected = idx;
            return true;
        }
        false
    }

    pub fn expand_subtree(&mut self, handle: &H5Handle, max_expand: usize) -> Result<usize> {
        let Some(root_row) = self.rows.get(self.selected).cloned() else {
            return Ok(0);
        };
        if root_row.kind != NodeKind::Group {
            return Ok(0);
        }
        let mut stack = vec![root_row.path];
        let mut count = 0usize;
        while let Some(path) = stack.pop() {
            if count >= max_expand {
                break;
            }
            self.ensure_loaded(handle, &path)?;
            if self.expanded.insert(path.clone()) {
                count += 1;
            }
            if let Some(children) = self.children_cache.get(&path) {
                for ch in children {
                    if ch.kind == NodeKind::Group {
                        stack.push(ch.path.clone());
                    }
                }
            }
        }
        self.rebuild_rows();
        Ok(count)
    }

    pub fn collapse_all(&mut self) {
        self.expanded.clear();
        self.expanded.insert("/".to_string());
        self.selected = 0;
        self.scroll_offset = 0;
        self.rebuild_rows();
    }

    /// Recursively load groups (bounded) so live filter `/` can search the whole tree.
    pub fn ensure_tree_loaded_for_filter(&mut self, handle: &H5Handle, max_groups: usize) {
        let mut stack = vec!["/".to_string()];
        let mut visited = 0usize;
        while let Some(path) = stack.pop() {
            if visited >= max_groups {
                break;
            }
            visited += 1;
            if self.ensure_loaded(handle, &path).is_err() {
                continue;
            }
            if let Some(children) = self.children_cache.get(&path) {
                for ch in children {
                    if ch.kind == NodeKind::Group {
                        stack.push(ch.path.clone());
                    }
                }
            }
        }
        self.rebuild_rows();
    }

    fn clamp_selection(&mut self) {
        if self.rows.is_empty() {
            self.selected = 0;
            self.scroll_offset = 0;
        } else if self.selected >= self.rows.len() {
            self.selected = self.rows.len() - 1;
        }
    }

    fn rebuild_rows(&mut self) {
        let mut rows = Vec::new();
        let query = self.filter_query.to_ascii_lowercase();
        let filtering = !query.is_empty();

        rows.push(TreeRow {
            path: "/".to_string(),
            name: "/".to_string(),
            depth: 0,
            kind: NodeKind::Group,
            is_expanded: self.expanded.contains("/") || filtering,
            dtype: None,
            shape: None,
            child_count: self.children_cache.get("/").map(|c| c.len() as u64),
        });

        if filtering {
            self.collect_filtered("/", 1, &query, &mut rows);
        } else if self.expanded.contains("/") {
            self.collect_expanded("/", 1, &mut rows);
        }

        self.rows = rows;
        self.clamp_selection();
    }

    fn collect_expanded(&self, group_path: &str, depth: usize, out: &mut Vec<TreeRow>) {
        let Some(children) = self.children_cache.get(group_path) else {
            return;
        };
        for ch in children {
            let is_exp = ch.kind == NodeKind::Group && self.expanded.contains(&ch.path);
            out.push(TreeRow {
                path: ch.path.clone(),
                name: ch.name.clone(),
                depth,
                kind: ch.kind.clone(),
                is_expanded: is_exp,
                dtype: ch.dtype.clone(),
                shape: ch.shape.clone(),
                child_count: ch.child_count,
            });
            if is_exp {
                self.collect_expanded(&ch.path, depth + 1, out);
            }
        }
    }

    fn subtree_matches(&self, entry: &ChildEntry, query: &str) -> bool {
        if entry.path.to_ascii_lowercase().contains(query)
            || entry.name.to_ascii_lowercase().contains(query)
        {
            return true;
        }
        if entry.kind == NodeKind::Group
            && let Some(children) = self.children_cache.get(&entry.path)
        {
            return children.iter().any(|c| self.subtree_matches(c, query));
        }
        false
    }

    fn collect_filtered(
        &self,
        group_path: &str,
        depth: usize,
        query: &str,
        out: &mut Vec<TreeRow>,
    ) {
        let Some(children) = self.children_cache.get(group_path) else {
            return;
        };
        for ch in children {
            if !self.subtree_matches(ch, query) {
                continue;
            }
            let is_group = ch.kind == NodeKind::Group;
            out.push(TreeRow {
                path: ch.path.clone(),
                name: ch.name.clone(),
                depth,
                kind: ch.kind.clone(),
                is_expanded: is_group,
                dtype: ch.dtype.clone(),
                shape: ch.shape.clone(),
                child_count: ch.child_count,
            });
            if is_group {
                self.collect_filtered(&ch.path, depth + 1, query, out);
            }
        }
    }
}
