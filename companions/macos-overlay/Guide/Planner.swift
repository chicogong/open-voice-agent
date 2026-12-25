import Foundation

// Optional fallback for phrasing outside the deterministic grammar. No window text or pixels.
enum LocalPlanner {
  struct Candidate: Decodable {
    let slot: String
    let action: String
    let argument: String
  }
  struct Response: Decodable { let response: String }
  static func plan(_ request: String, count: Int) async throws -> [PlannedStep] {
    try SpokenIntent.checkPlan(request)
    let prompt = """
      Convert the user goal to an ordered JSON object {"steps":[{"slot":"A","action":"click","argument":"Preview"}]}.
      Allowed slots: \(ActionPlan.names.prefix(count).joined(separator:",")). A is default. Preserve step order.
      Allowed actions: click (literal button label), insert (verbatim user text, no surrounding quotes), down or up (empty argument).
      Never invent text. Never press Return, send, purchase, delete, save, login or publish. Return empty steps when unsupported.
      Example: 在A按预览和下一步，去B写上「你好」，去C往下看
      {"steps":[{"slot":"A","action":"click","argument":"预览"},{"slot":"A","action":"click","argument":"下一步"},{"slot":"B","action":"insert","argument":"你好"},{"slot":"C","action":"down","argument":""}]}
      Goal: \(request)
      """
    var req = URLRequest(url: URL(string: "http://127.0.0.1:11434/api/generate")!)
    req.httpMethod = "POST"
    req.timeoutInterval = 30
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.httpBody = try JSONSerialization.data(withJSONObject: [
      "model": ProcessInfo.processInfo.environment["OVA_DESKTOP_MODEL"] ?? "qwen3:4b-instruct",
      "think": false, "stream": false, "format": "json", "prompt": prompt,
      "options": ["temperature": 0, "num_predict": 400],
    ])
    let session = URLSession(configuration: .ephemeral)
    defer { session.invalidateAndCancel() }
    let (data, response) = try await session.data(for: req)
    guard (response as? HTTPURLResponse)?.statusCode == 200 else {
      throw ActionFailure("本机规划模型不可用，请分步说明。")
    }
    let result = try JSONDecoder().decode(Response.self, from: data)
    let rows =
      try JSONDecoder().decode([String: [Candidate]].self, from: Data(result.response.utf8))[
        "steps"] ?? []
    guard !rows.isEmpty else { throw ActionFailure("没有可执行的安全步骤，请说出窗口、操作和目标。") }
    return try validate(rows, request: request, count: count)
  }

  static func validate(_ rows: [Candidate], request: String, count: Int) throws -> [PlannedStep] {
    try SpokenIntent.checkPlan(request)
    let keyText = normalized(request)
    let steps = try rows.map { row -> PlannedStep in
      guard let i = ActionPlan.names.firstIndex(of: row.slot) else { throw GuideError.changed }
      let op: Operation
      switch row.action {
      case "click":
        let key = normalized(row.argument)
        guard !key.isEmpty, ["点", "按", "选择"].contains(where: keyText.contains),
          normalized(request).contains(key)
            || labelPairs.contains(where: {
              $0.contains(key) && $0.contains(where: { normalized(request).contains($0) })
            })
        else { throw ActionFailure("按钮名未出现在请求中。") }
        op = .click(row.argument)
      case "insert":
        guard !row.argument.isEmpty,
          ["输入", "填写", "写入", "写上", "填入"].contains(where: keyText.contains),
          request.contains("「" + row.argument + "」") || request.contains("“" + row.argument + "”")
        else { throw ActionFailure("输入内容必须来自你的原话。") }
        op = .insert(row.argument)
      case "up", "down":
        let down = row.action == "down"
        let cues = down ? ["往下", "向下", "下滚", "下翻", "下滑"] : ["往上", "向上", "上滚", "上翻", "上滑"]
        guard cues.contains(where: keyText.contains) else { throw ActionFailure("无法核对滚动方向。") }
        op = .scroll(down ? 1 : -1)
      default: throw ActionFailure("不支持该操作。")
      }
      return PlannedStep(slot: i, action: op)
    }
    return try ActionPlan.validate(steps, count: count)
  }
}
