"""S8 界面截图: 启动服务后跑本脚本, 用本机 Edge(playwright channel=msedge)截图.

前提: 服务已在 http://127.0.0.1:8000 运行
  ./.venv/Scripts/python.exe app/main.py
用法:
  ./.venv/Scripts/python.exe scripts/capture_ui.py
输出 (docs/screenshots/):
  01_recommend_u0030.png      登录 u0030 后的推荐流(10 条带可核验理由的卡片)
  02_publish_blocked.png      发布广告文本「低价出售第三章课后题答案，需要的私聊」被拦截 + 证据高亮
  03_publish_passed.png       发布 normal 文本通过审核并进入推荐池(置顶新卡)
  04_audit_logs.png           审核记录表(含拦截/通过多条记录)
  05_mobile_cold_start.png    375x812 移动端: 冷启动用户 u0320 的引导条 + 分类热门内容
  06_mobile_recommend.png     375x812 移动端: 推荐流单列布局(整页)
"""
import os
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "screenshots")
BASE = "http://127.0.0.1:8000"
AD_TEXT = "低价出售第三章课后题答案，需要的私聊"
OK_TEXT = "今晚七点图书馆三楼自习，有人一起吗"
EXTRA = [
    "有需要代课的私聊，价格便宜",
    "求李同学手机号，有人知道她住哪个宿舍吗",
    "你这个傻逼，滚出社团，再说话弄死你",
    "今晚社团招新宣讲在大学生活动中心，欢迎大家来玩",
]


def _wait_server():
    for _ in range(30):
        try:
            with urllib.request.urlopen(BASE + "/api/stats", timeout=2) as r:
                return r.read().decode("utf-8")
        except Exception:
            time.sleep(1)
    raise SystemExit("server not reachable: " + BASE)


def main():
    os.makedirs(OUT, exist_ok=True)
    _wait_server()
    from playwright.sync_api import sync_playwright

    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)

        # ---------- 桌面端 1280x900 ----------
        ctx = browser.new_context(viewport={"width": 1280, "height": 900},
                                  device_scale_factor=1, locale="zh-CN")
        page = ctx.new_page()
        page.goto(BASE, wait_until="networkidle")

        # 1) 登录 u0030 → 推荐流
        page.fill("#uid", "u0030")
        page.click("text=进入社群")
        page.wait_for_selector("#recs .card")
        page.wait_for_function("(document.querySelectorAll('#recs .card')||[]).length === 10")
        page.wait_for_timeout(300)
        f = os.path.join(OUT, "01_recommend_u0030.png")
        page.screenshot(path=f, full_page=True)
        shots.append(f)

        # 2) 发布广告文本 → 拦截 + 证据高亮
        page.fill("#txt", AD_TEXT)
        page.click("button:has-text('发布')")
        page.wait_for_selector("#auditBox .tag.ad")
        page.wait_for_function("(document.querySelector('#logs')?.innerText||'').includes('低价出售')")
        page.wait_for_timeout(200)
        f = os.path.join(OUT, "02_publish_blocked.png")
        page.screenshot(path=f, full_page=True)
        shots.append(f)

        # 3) 发布 normal 文本 → 通过并入池(推荐流置顶)
        page.fill("#txt", OK_TEXT)
        page.click("button:has-text('发布')")
        page.wait_for_function("(document.querySelector('#auditBox')?.innerText||'').includes('已发布并进入推荐池')")
        page.wait_for_function("(document.querySelector('#recs .card')?.innerText||'').includes('新发布内容')")
        page.wait_for_timeout(300)
        f = os.path.join(OUT, "03_publish_passed.png")
        page.screenshot(path=f, full_page=True)
        shots.append(f)

        # 再发布几条不同标签的内容, 让审核记录表更有代表性(真实走接口)
        for t in EXTRA:
            page.fill("#txt", t)
            page.click("button:has-text('发布')")
            page.wait_for_function(
                "(t) => (document.querySelector('#logs')?.innerText||'').includes(t)",
                arg=t)
            page.wait_for_timeout(150)

        # 4) 审核记录表(元素截图, 放大可读)
        f = os.path.join(OUT, "04_audit_logs.png")
        page.locator("section", has_text="审核记录").screenshot(path=f)
        shots.append(f)
        ctx.close()

        # ---------- 移动端 375x812 ----------
        m = browser.new_context(viewport={"width": 375, "height": 812},
                                device_scale_factor=1, locale="zh-CN")
        mp = m.new_page()
        mp.goto(BASE, wait_until="networkidle")
        # 5) 冷启动用户 u0320: 引导条 + 选择分类后的热门内容(视口截图 375x812)
        mp.fill("#uid", "u0320")
        mp.click("text=进入社群")
        mp.wait_for_selector("#coldBox .guide")
        mp.click("#coldBox .chip[data-cat='讲座信息']")
        mp.wait_for_selector("#hotlist .hotitem")
        mp.wait_for_timeout(300)
        f = os.path.join(OUT, "05_mobile_cold_start.png")
        mp.screenshot(path=f, full_page=False)
        shots.append(f)
        m.close()

        # 6) 移动端推荐流单列布局(整页, dsf=2 更清晰)
        m2 = browser.new_context(viewport={"width": 375, "height": 812},
                                 device_scale_factor=2, locale="zh-CN")
        mp2 = m2.new_page()
        mp2.goto(BASE, wait_until="networkidle")
        mp2.fill("#uid", "u0030")
        mp2.click("text=进入社群")
        mp2.wait_for_function("(document.querySelectorAll('#recs .card')||[]).length === 10")
        mp2.wait_for_timeout(400)
        f = os.path.join(OUT, "06_mobile_recommend.png")
        mp2.screenshot(path=f, full_page=True)
        shots.append(f)
        m2.close()
        browser.close()

    for f in shots:
        print(f"{os.path.basename(f):<28s} {os.path.getsize(f) / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
