import React from "react";
import { Image } from "react-native";
import { render } from "@testing-library/react-native";
import AnnotatedPhoto from "./AnnotatedPhoto";
import type { Concern } from "./api";

// Image.getSize hits native code this test environment doesn't provide, and
// the real size isn't relevant to the box/legend rendering under test.
jest.spyOn(Image, "getSize").mockImplementation((_uri, success) => success(100, 100));

function concern(overrides: Partial<Concern>): Concern {
  return {
    id: "acne",
    detected: true,
    confidence: 0.9,
    status: "fair",
    source: "classifier+detector",
    boxes: [],
    ...overrides,
  };
}

describe("AnnotatedPhoto", () => {
  it("draws a box and legend entry for a concern with a real detector box", async () => {
    const { getAllByText } = await render(
      <AnnotatedPhoto
        uri="file:///fake.jpg"
        result={[concern({ id: "wrinkles", boxes: [[0.1, 0.1, 0.3, 0.2]] })]}
      />
    );
    // "Rides" appears twice: the floating tag over the box, and the legend entry.
    expect(getAllByText("Rides")).toHaveLength(2);
  });

  // Regression test: classifier-only detections ship with boxes: [] (see
  // models.py's source: "classifier"). Before the DEFAULT_BOX fallback was
  // added, these concerns were silently dropped from the overlay entirely.
  it("still draws a box and legend entry when boxes is empty (classifier-only detection)", async () => {
    const { getAllByText } = await render(
      <AnnotatedPhoto
        uri="file:///fake.jpg"
        result={[concern({ id: "dark_spots", source: "classifier", boxes: [] })]}
      />
    );
    expect(getAllByText("Taches")).toHaveLength(2);
  });

  it("ignores concerns that were not detected", async () => {
    const { queryByText } = await render(
      <AnnotatedPhoto
        uri="file:///fake.jpg"
        result={[concern({ id: "acne", detected: false })]}
      />
    );
    expect(queryByText("Acné")).toBeNull();
  });

  it("renders nothing in the legend when there are no detected concerns", async () => {
    const { queryByText } = await render(<AnnotatedPhoto uri="file:///fake.jpg" result={[]} />);
    expect(queryByText("Acné")).toBeNull();
  });
});
