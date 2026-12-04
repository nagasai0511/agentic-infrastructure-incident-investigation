"""Make a minimal Bedrock Converse request to verify local configuration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from .bedrock import BedrockLLM, BedrockSettings, create_chat_model


class ConnectivityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]


def main() -> None:
    settings = BedrockSettings.from_environment()
    llm = BedrockLLM(create_chat_model(settings))
    llm.invoke_json(
        system_prompt=(
            "This is a connectivity check. Return only JSON "
            'with the shape {"status":"ok"}.'
        ),
        payload={"purpose": "Bedrock connectivity check"},
        output_model=ConnectivityResponse,
    )
    print("Bedrock Converse connectivity succeeded.")


if __name__ == "__main__":
    main()
