import os
import time
import base64
from typing import Dict, Any, Optional
from inference_sdk import InferenceHTTPClient

# Variáveis globais do workflow
WORKSPACE_NAME = "felipe-gomes-j0qef"
WORKFLOW_ID = "rumo-ao-champs-logic"
SERVERLESS_URL = "https://serverless.roboflow.com"


class RoboflowInferenceError(Exception):
    """Exceção customizada quando a inferência do Workflow falhar."""
    pass


def get_inference_client() -> InferenceHTTPClient:
    """Inicializa o cliente do Roboflow lendo a API Key da variável de ambiente."""
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise ValueError(
            "ROBOFLOW_API_KEY não foi encontrada. "
            "Defina a variável de ambiente ROBOFLOW_API_KEY antes de rodar."
        )
    
    return InferenceHTTPClient(
        api_url=SERVERLESS_URL,
        api_key=api_key
    )


def run_rumo_ao_champs_workflow(
    image_input: str,
    parameters: Optional[Dict[str, Any]] = None,
    max_retries: int = 3,
    backoff_factor: float = 1.0,
    output_image_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executa o workflow 'Rumo ao Champs Logic' para a imagem fornecida.
    """
    client = get_inference_client()
    params = parameters or {}
    image_payload = {"image": image_input}

    for attempt in range(1, max_retries + 1):
        try:
            results = client.run_workflow(
                workspace_name=WORKSPACE_NAME,
                workflow_id=WORKFLOW_ID,
                images=image_payload,
                parameters=params,
                use_cache=True
            )
            
            # O SDK retorna uma lista com os resultados por imagem
            if isinstance(results, list) and len(results) > 0:
                output_data = results[0]
            else:
                output_data = results

            # Trata saídas de imagem em base64 se houver
            _process_image_outputs(output_data, output_image_path)

            return output_data

        except Exception as err:
            if attempt == max_retries:
                raise RoboflowInferenceError(f"Falha no Workflow Roboflow após {max_retries} tentativas: {err}") from err
            time.sleep(backoff_factor * (2 ** (attempt - 1)))


def _process_image_outputs(output_data: Dict[str, Any], save_path: Optional[str] = None) -> None:
    """Decodifica e salva imagens base64 retornadas no disco."""
    if not isinstance(output_data, dict):
        return
        
    for key, value in list(output_data.items()):
        if isinstance(value, dict) and value.get("type") == "base64":
            b64_string = value.get("value", "")
            if save_path and b64_string:
                with open(save_path, "wb") as f:
                    f.write(base64.b64decode(b64_string))
            output_data[key] = f"[Base64 Image Saved to {save_path}]" if save_path else "[Base64 Image Data]"