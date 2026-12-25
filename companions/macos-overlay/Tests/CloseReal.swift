import AppKit

let tag = CommandLine.arguments[1]
guard tag.hasPrefix("XiaoO-"), tag.count == 12 else { exit(1) }
func get(_ e: AXUIElement, _ key: String) -> AnyObject? {
  var v: CFTypeRef?
  AXUIElementCopyAttributeValue(e, key as CFString, &v)
  return v
}
for a in NSWorkspace.shared.runningApplications
where ["com.apple.TextEdit", "com.apple.Preview", "com.google.Chrome"].contains(
  a.bundleIdentifier ?? "")
{
  let app = AXUIElementCreateApplication(a.processIdentifier)
  for w in get(app, "AXWindows") as? [AXUIElement] ?? []
  where (get(w, "AXTitle") as? String ?? "").hasPrefix(tag) {
    let title = get(w, "AXTitle") as? String ?? ""
    if [tag + ".txt", tag + " Passed", tag + " Web", tag + " First", tag + " Wrong"].contains(title)
      || title.hasPrefix(tag + ".pdf – ")
    {
      if let c = get(w, "AXCloseButton"), CFGetTypeID(c) == AXUIElementGetTypeID() {
        print(
          a.bundleIdentifier!,
          AXUIElementPerformAction(c as! AXUIElement, "AXPress" as CFString).rawValue)
      }
    }
  }
}
