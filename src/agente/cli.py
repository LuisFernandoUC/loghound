"""Linea de comandos del agente.

    python -m src.agente.cli --texto "Bloque con E5:3 E9:3 E11:3 E26:3 E20:1"
    python -m src.agente.cli --proveedor anthropic --texto "..."       # ANTHROPIC_API_KEY
    python -m src.agente.cli --proveedor openai --texto "..."          # p. ej. Ollama local

Sin --texto abre un modo interactivo. El registro de invocaciones queda en results/agent_log.jsonl.
"""
import argparse
import sys

from src.agente.agente import Agente
from src.agente.herramientas import DetectorBloques
from src.agente.llm import AnthropicProveedor, OpenAICompatibleProveedor, ProveedorLocalReglas
from src.data import RAIZ


def crear_proveedor(nombre, modelo=None, base_url=None):
    if nombre == "local":
        return ProveedorLocalReglas()
    if nombre == "anthropic":
        return AnthropicProveedor(modelo=modelo)
    return OpenAICompatibleProveedor(base_url=base_url, modelo=modelo)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proveedor", choices=["local", "anthropic", "openai"], default="local")
    ap.add_argument("--modelo", help="modelo del proveedor (por defecto, el de la variable de entorno)")
    ap.add_argument("--base-url", help="URL base para el proveedor openai (por defecto Ollama local)")
    ap.add_argument("--texto", help="consulta del usuario")
    ap.add_argument("--log", default=str(RAIZ / "results" / "agent_log.jsonl"))
    args = ap.parse_args(argv)

    agente = Agente(crear_proveedor(args.proveedor, args.modelo, args.base_url),
                    DetectorBloques.cargar(), ruta_log=args.log)
    consultas = [args.texto] if args.texto else iter(lambda: input("Consulta (vacia para salir): ").strip(), "")
    for q in consultas:
        out = agente.consultar(q)
        print("\n" + out["respuesta"])
        print(f"\n[verificador: {'ok' if out['verificacion']['ok'] else out['verificacion']['problemas']}] "
              f"[invocaciones: {len(out['resultados'])}] [registro: {args.log}]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
