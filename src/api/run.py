import hydra
from omegaconf import DictConfig, OmegaConf
import uvicorn


@hydra.main(version_base=None, config_path="../../configs/service", config_name="config")
def main(cfg: DictConfig) -> None:
    print("[run] effective config:\n", OmegaConf.to_yaml(cfg))

    app_str = "src.api.main:app"  

    uvicorn.run(
        app_str,
        host=cfg.api.host,
        port=int(cfg.api.port),
        reload=bool(cfg.api.reload),
        workers=int(cfg.api.workers),
        log_level=str(cfg.api.log_level),
    )


if __name__ == "__main__":
    main()


