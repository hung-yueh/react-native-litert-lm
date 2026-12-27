import { extractFileName, resolveModelFileName, toLocalPath } from "../core/modelPath";

describe("modelPath", () => {
  it("strips query strings from URLs", () => {
    expect(extractFileName("https://example.com/model.litertlm?token=abc")).toBe(
      "model.litertlm",
    );
  });

  it("resolveModelFileName uses basename for paths and URLs", () => {
    expect(resolveModelFileName("/data/models/foo.litertlm")).toBe("foo.litertlm");
    expect(resolveModelFileName("bare-name.bin")).toBe("bare-name.bin");
  });

  it("toLocalPath turns a file:// URI into its path and leaves the rest alone", () => {
    expect(toLocalPath("file:///data/My%20model.litertlm")).toBe("/data/My model.litertlm");
    expect(toLocalPath("file:///data/100%.litertlm")).toBe("/data/100%.litertlm");
    expect(toLocalPath("/data/My%20model.litertlm")).toBe("/data/My%20model.litertlm");
    expect(toLocalPath("https://example.com/a%20b.litertlm")).toBe("https://example.com/a%20b.litertlm");
  });
});
