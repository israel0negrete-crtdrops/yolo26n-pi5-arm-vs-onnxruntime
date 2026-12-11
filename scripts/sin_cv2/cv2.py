"""Sustituto vacío de OpenCV. La API de Arm sólo usa cv2 para el letterbox
del detector de alto nivel; la sesión de tensores no lo necesita. Así ONNX
Runtime y el runtime de Arm corren en el MISMO entorno (mismo numpy, mismo
Python). Si algo intenta usar cv2 aquí, falla en voz alta."""
def __getattr__(nombre):
    raise ImportError(f"cv2.{nombre} no está disponible en este entorno (sustituto vacío)")
