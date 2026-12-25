import Foundation

enum SpokenIntent {
  static let pauses = ["停一", "听一", "停一下", "听一下", "等一下", "等等", "清除", "暂停", "先停一下", "先别说了"]
  static func acknowledgement(_ key: String) -> Bool {
    ["嗯", "嗯嗯", "哦", "好", "好的", "啊", "对", "对对", "我在听", "你继续"].contains(key)
  }
  // Partial transcripts can pause output, never dispatch actions.
  static func interruption(_ key: String) -> Bool {
    pauses.contains(key) || ["不对", "等会", "说错了", "不是这个", "先别点"].contains(where: key.hasPrefix)
  }
  static func correction(_ text: String) -> String {
    guard !text.contains("「"), !text.contains("“"), !text.contains("输入"), !text.contains("写入")
    else { return text }
    for separator in ["，不对，", "，说错了，", "不对改成", "不对换成", "不对，", "说错了，"] {
      if let r = text.range(of: separator, options: .backwards) {
        let revised = String(text[r.upperBound...]).trimmingCharacters(in: .whitespaces)
        if !revised.isEmpty { return revised }
      }
    }
    return text
  }

  static func checkPlan(_ text: String) throws {
    var command = ""
    var quoted = false
    for c in text {
      if "「“".contains(c) { quoted = true }
      if !quoted { command.append(c) }
      if "」”".contains(c) { quoted = false }
    }
    let key = normalized(command)
    guard !quoted else { throw ActionFailure("请补全引号。") }
    if [
      "不要", "先别", "别点", "别按", "别输入", "别滚", "别操作", "不用", "取消操作", "禁止", "不需要", "停止操作", "donot",
      "dont",
    ].contains(where: key.contains) {
      throw ActionFailure("已暂停，没有执行操作。请重新说出需要的步骤。")
    }
    if ["发送", "支付", "删除", "付款", "购买", "提交", "发布"].contains(where: key.contains) {
      throw ActionFailure("这项操作需要你手动完成，没有执行其他步骤。")
    }
  }

  // Only a complete, literal location request may bypass the model.
  static func labelGroup(_ text: String) -> [String]? {
    var q = normalized(text)
    for prefix in ["请", "帮我", "麻烦", "那", "找到", "找一下", "找", "指出"] where q.hasPrefix(prefix) {
      q.removeFirst(prefix.count)
    }
    for suffix in ["呢", "在哪里", "在哪儿", "在哪", "的位置", "按钮"] where q.hasSuffix(suffix) {
      q.removeLast(suffix.count)
    }
    return labelPairs.first { $0.contains(q) }
  }
}
