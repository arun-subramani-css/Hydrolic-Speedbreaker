from inference import InferencePipeline
import cv2

def my_sink(result, video_frame):

    # Show the annotated output image (from workflow)
    if result.get("output_image"):
        frame = result["output_image"].numpy_image

        cv2.imshow("Live Detection", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            pipeline.stop()

    # Print predictions in terminal
    print("Predictions:", result.get("predictions", []))


pipeline = InferencePipeline.init_with_workflow(
    api_key="5l1vD8bsOIcJViYp2Yuc",
    workspace_name="ambulan-od1gs",
    workflow_id="custom-workflow-5",
    video_reference=0,      # Mac default webcam
    max_fps=30,
    on_prediction=my_sink
)

try:
    pipeline.start()
    pipeline.join()
except KeyboardInterrupt:
    print("Stopping...")
finally:
    cv2.destroyAllWindows()