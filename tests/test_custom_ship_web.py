import unittest
from pathlib import Path


class CustomShipWebTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1] / "frontend"

    def test_custom_ship_form_and_local_persistence_are_present(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="customShipName"', html)
        self.assertIn('id="customSecondaryRange"', html)
        self.assertIn("localStorage.setItem", javascript)
        self.assertIn("custom_ship_name", javascript)
        self.assertIn("custom_secondary_range", javascript)

    def test_custom_ship_uses_tabs_and_scrollable_complete_presets(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")
        stylesheet = (self.ROOT / "custom_ship.css").read_text(encoding="utf-8")

        self.assertIn('data-ship-tab="presets"', html)
        self.assertIn('data-ship-tab="custom"', html)
        self.assertIn('id="saveCustomPresetBtn"', html)
        self.assertIn("/api/custom-ship-presets", javascript)
        self.assertIn("custom_ship_presets", javascript)
        self.assertIn(".ship-preset-scroll", stylesheet)
        self.assertIn("overflow-y: auto", stylesheet)
        self.assertIn("max-height: clamp(144px, 30vh, 240px)", stylesheet)
        self.assertIn('id="shipList" tabindex="0"', html)
        self.assertNotIn('id="shipPageControls"', html)
        self.assertNotIn("pageSize=2", javascript)
        self.assertIn('shipList.innerHTML=shipItems.join("")', javascript)
        self.assertIn("shipList.scrollTop=previousShipScroll", javascript)
        self.assertNotIn('class="history-resume"', javascript)

    def test_saved_presets_have_delete_action_and_stop_is_terminal(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")
        stylesheet = (self.ROOT / "custom_ship.css").read_text(encoding="utf-8")

        self.assertIn("开始自动战斗", html)
        self.assertIn("终止任务", html)
        self.assertNotIn("问题处理后重试", html)
        self.assertNotIn('id="retryBtn"', html)
        self.assertNotIn('id="manualResumeBtn"', html)
        self.assertIn('state.paused?"继续":"暂停"', javascript)
        self.assertIn('$("#startBtn").onclick=(event)=>{if(!event.detail)return;primaryAction();}', javascript)
        self.assertNotIn('$("#retryBtn")', javascript)
        self.assertNotIn('$("#manualResumeBtn")', javascript)
        self.assertIn("deleteCustomPreset", javascript)
        self.assertIn("/api/custom-ship-presets/delete", javascript)
        self.assertIn("state.terminating", javascript)
        self.assertIn(".delete-preset-button", stylesheet)

    def test_brand_icon_only_opens_the_local_plugin(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="brandMonogram"', html)
        self.assertIn("127.0.0.1:8901/api/health", javascript)
        self.assertIn('window.open(page,"local-accounts")', javascript)
        self.assertIn("brand.addEventListener(\"click\",open)", javascript)
        # A public install has no plugin: the handler simply returns.
        self.assertIn("if(!available)return;", javascript)

    def test_window_mode_switch_offers_fixed_1080_client(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")

        self.assertIn('data-window-mode="fixed1080"', html)
        self.assertIn('data-window-mode="fixed1080"', html)
        self.assertIn("1920×1080", html)
        self.assertNotIn('data-window-mode="fixed720"', html)
        self.assertNotIn("1280×720", html)
        self.assertIn("wows_window_mode", javascript)
        self.assertIn("window_mode:windowMode()", javascript)

    def test_live_layout_is_aligned_and_log_follow_respects_user_scroll(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (self.ROOT / "app.js").read_text(encoding="utf-8")
        stylesheet = (self.ROOT / "styles.css").read_text(encoding="utf-8")

        self.assertIn('class="stage-title"', html)
        self.assertIn("run-id-chip", html)
        self.assertIn("initializeLogFollowing", javascript)
        self.assertIn("renderLiveLog(data.log)", javascript)
        self.assertIn("logIsAtBottom", javascript)
        self.assertIn("if(text===logViewState.lastText)return", javascript)
        self.assertIn(".stage-title", stylesheet)
        self.assertIn(".float-log", stylesheet)

    def test_narrow_console_pairs_task_totals_with_preset_rail(self):
        stylesheet = (self.ROOT / "styles.css").read_text(encoding="utf-8")

        self.assertIn('grid-template-areas:"preset live" "totals live"', stylesheet)
        self.assertIn("grid-template-columns:clamp(245px,26vw,275px) minmax(0,1fr)", stylesheet)
        self.assertIn(".totals-card .task-history{max-height:180px;overflow:auto", stylesheet)
        self.assertIn('grid-template-areas:"preset live totals"', stylesheet)

    def test_live_player_marker_uses_navigation_arrow_silhouette(self):
        html = (self.ROOT / "index.html").read_text(encoding="utf-8")
        stylesheet = (self.ROOT / "styles.css").read_text(encoding="utf-8")

        self.assertIn(
            'class="ship-marker" id="mapPlayer" aria-label="舰船位置"',
            html,
        )
        self.assertIn(
            "clip-path:polygon(50% 0,100% 100%,50% 76%,0 100%)",
            stylesheet,
        )
        self.assertIn("background:currentColor", stylesheet)


if __name__ == "__main__":
    unittest.main()
