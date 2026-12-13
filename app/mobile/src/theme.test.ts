import { colors, spacing, concernColor, concernColors } from "./theme";

describe("spacing", () => {
  it("scales by 4 units", () => {
    expect(spacing(0)).toBe(0);
    expect(spacing(1)).toBe(4);
    expect(spacing(5)).toBe(20);
  });
});

describe("concernColor", () => {
  it("returns the dedicated color for a known concern", () => {
    expect(concernColor("acne")).toBe(concernColors.acne);
    expect(concernColor("dark_circle")).toBe(concernColors.dark_circle);
  });

  it("falls back to the default clay color for an unknown concern id", () => {
    expect(concernColor("something_not_in_the_map")).toBe(colors.clay);
  });
});
