# 即時報價與準時更新：Cloudflare Worker 設定

GitHub 的排程常常晚好幾個小時才跑，所以盤中報價和每日更新改由一個免費的 Cloudflare Worker 負責：

- **即時報價**：打開 App 時，App 透過 Worker 向證交所抓你持股的報價；開盤時每分鐘自動更新。
- **準時更新收盤資料**：Worker 每個交易日 16:40 叫 GitHub 跑每日資料更新。

免費方案每天 10 萬次請求，個人使用綽綽有餘。持股代號只會送到你自己的 Worker。

## 1. 建立 Worker（約 5 分鐘）

1. 到 https://dash.cloudflare.com 註冊並登入（免費）。
2. 左側選單 **Workers & Pages** → **Create** → **Create Worker**，名稱隨意（例如 `twbt-quote`）→ **Deploy**。
3. 按 **Edit code**，把編輯器裡的內容全部刪掉，貼上本 repo 的 [`app/worker.js`](worker.js) 全文 → **Deploy**。
4. 記下 Worker 網址，長得像 `https://twbt-quote.<你的帳號>.workers.dev`。
5. 測試：開盤時間用瀏覽器打開 `<Worker 網址>/quote?codes=0050,2881`，應該看到含價格的 JSON。

## 2. 讓 Worker 每天準時觸發更新（約 5 分鐘）

**先在 GitHub 建一個只能動 twbt 的 token：**

1. GitHub 右上角頭像 → **Settings** → 最下面 **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**。
2. Repository access 選 **Only select repositories** → 選 `twbt`。
3. Permissions → Repository permissions → **Actions** 設成 **Read and write**，其他不用動。
4. 有效期限最長一年，到期前要重新產生並更新到 Worker。
5. **Generate token**，複製那串 token（只會顯示一次）。

**再到 Cloudflare 的 Worker 設定：**

1. Worker 頁面 → **Settings** → **Variables and Secrets** → **Add**：
   - `GH_REPO`，類型 Text，值 `bronson0413/twbt`
   - `ALLOWED_ORIGIN`，類型 Text，值 `https://bronson0413.github.io`
   - `GH_TOKEN`，類型 **Secret**，值貼上剛剛的 token
2. **Settings** → **Triggers** → **Cron Triggers** → **Add**，填 `40 8 * * 1-5`（Cloudflare 用 UTC，等於台北時間週一到週五 16:40）。
3. 測試：打開 `<Worker 網址>/health`，應該顯示 `"token": true`。

## 3. App 裡填網址

App → **設定** → **即時報價** → 貼上 Worker 網址 → **完成**。最上面那行變成「即時報價 HH:MM:SS」就成功了。

介面名稱如果和上面寫的不一樣（Cloudflare 和 GitHub 偶爾會改版），找意思相近的選項即可。
