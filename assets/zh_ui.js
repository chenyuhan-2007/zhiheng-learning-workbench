(() => {
  const doc = window.parent.document;
  const translations = {
    "Deploy": "在线发布",
    "Rerun": "重新运行",
    "Always rerun": "始终重新运行",
    "Source file changed.": "源文件已更新。",
    "Settings": "设置",
    "Print": "打印",
    "Record a screencast": "录制屏幕",
    "About": "关于",
    "Developer options": "开发者选项",
    "Clear cache": "清除缓存",
    "Stop": "停止",
    "Stop running": "停止运行",
    "Running...": "运行中…",
    "Made with Streamlit": "由 Streamlit 提供支持",
    "Report a bug": "反馈问题",
    "Get help": "获取帮助",
    "View source": "查看源码",
    "Cookie preferences": "Cookie 偏好设置",
    "Deploy this app": "在线发布此应用",
    "Deploy this app using...": "选择方式在线发布此应用",
    "Streamlit Community Cloud": "Streamlit 社区云",
    "Other platforms": "其他平台",
    "For community, always free": "面向社区，永久免费",
    "For enterprise": "面向企业",
    "For custom deployment": "自定义部署",
    "Deploy now": "立即发布",
    "Learn more": "了解更多",
    "Start trial": "开始试用",
    "For personal hobbies and learning": "用于个人学习与兴趣项目",
    "Deploy unlimited public apps": "可发布不限数量的公开应用",
    "Explore and learn from Streamlit's community and popular apps": "浏览并学习 Streamlit 社区及热门应用",
    "Enterprise-level security, support, and fully managed infrastructure": "企业级安全、支持和全托管基础设施",
    "Deploy unlimited private apps with role-based sharing": "发布不限数量的私有应用并支持按角色共享",
    "Integrate with Snowflake's full data stack": "与 Snowflake 完整数据栈集成",
    "Deploy on your own hardware or cloud service": "部署到自有硬件或云服务",
    "Set up and maintain your own authentication, reverse proxy, and costs": "自行配置认证、反向代理并承担运维成本",
  };
  const scopeSelector = [
    "header",
    '[data-testid="stToolbar"]',
    '[data-testid="stStatusWidget"]',
    '[data-testid="stAppDeployButton"]',
    '[data-baseweb="menu"]',
    '[role="menu"]',
    '[data-baseweb="popover"]',
    '[role="dialog"]',
    "footer",
  ].join(",");

  function translateNode(node) {
    if (!node || !node.nodeValue) return;
    const trimmed = node.nodeValue.trim();
    const translated = translations[trimmed];
    if (translated && trimmed !== translated) {
      node.nodeValue = node.nodeValue.replace(trimmed, translated);
    }
  }

  function translateAttributes(root) {
    root.querySelectorAll("[aria-label], [title]").forEach((element) => {
      ["aria-label", "title"].forEach((attribute) => {
        const value = element.getAttribute(attribute);
        if (value && translations[value.trim()]) {
          element.setAttribute(attribute, translations[value.trim()]);
        }
      });
    });
  }

  function translateScopes() {
    doc.querySelectorAll(scopeSelector).forEach((root) => {
      translateAttributes(root);
      const walker = doc.createTreeWalker(
        root,
        NodeFilter.SHOW_TEXT,
        null
      );
      let node = walker.nextNode();
      while (node) {
        translateNode(node);
        node = walker.nextNode();
      }
    });
  }

  translateScopes();
  const observer = new MutationObserver(() => translateScopes());
  observer.observe(doc.body, {
    childList: true,
    subtree: true,
    characterData: true,
  });
  window.setInterval(translateScopes, 700);
})();
