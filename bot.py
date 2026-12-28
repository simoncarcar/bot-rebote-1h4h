import os
import sys
import json
import time
import ccxt
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, timezone

if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as f:
        for line in f:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ[k] = v

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
HISTORIAL_FILE = "historial_alertas.json"
STATS_FILE = "estadisticas_diarias.json"
MIS_MONEDAS = ["BTC", "ETH", "NEO", "ADA", "DOT", "XRP", "SOL", "LINK", "EDEN", "OPENEDEN"]
VOL_MIN_USDT = 300_000
TZ_ARG = timezone(timedelta(hours=-3))

def enviar_telegram(mensaje):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Faltan configurar TELEGRAM_TOKEN o TELEGRAM_CHAT_ID")
        return
    url = "https://api.telegram.org" + chr(47) + "bot" + str(TELEGRAM_TOKEN) + "/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": mensaje,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    for intento in range(3):
        try:
            r = requests.post(url, json=payload, timeout=25)
            if r.status_code == 200:
                print("Mensaje enviado a Telegram correctamente.")
                return
            else:
                print(f"Error Telegram ({r.status_code}): {r.text}")
        except Exception as e:
            print(f"Intento {intento + 1}/3 fallido enviando a Telegram: {e}")
        time.sleep(2)

def cargar_historial():
    if os.path.exists(HISTORIAL_FILE):
        try:
            with open(HISTORIAL_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def guardar_historial(historial):
    limite_utc = datetime.now(timezone.utc) - timedelta(hours=48)
    historial = {
        k: ts for k, ts in historial.items()
        if datetime.fromisoformat(ts) >= limite_utc
    }
    with open(HISTORIAL_FILE, "w", encoding="utf-8") as f:
        json.dump(historial, f, indent=2, ensure_ascii=False)

def ya_alertado(historial, clave, minutos_espera):
    ahora = datetime.now(timezone.utc)
    if clave in historial:
        ultima = datetime.fromisoformat(historial[clave])
        if ahora - ultima < timedelta(minutes=minutos_espera):
            return True
    return False

def cargar_stats():
    hoy_arg = datetime.now(TZ_ARG).strftime("%Y-%m-%d")
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "operaciones" in data:
                    return data
        except Exception:
            pass
    return {"fecha_activa": hoy_arg, "ultimo_reporte": "", "operaciones": []}

def guardar_stats(stats):
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

def registrar_operacion(stats, exchange_name, symbol, par_limpio, tipo, timeframe, entrada, tp, sl):
    ahora_arg = datetime.now(TZ_ARG)
    stats["operaciones"].append({
        "id": f"{exchange_name}_{timeframe}_{par_limpio}_{tipo}_{int(ahora_arg.timestamp())}",
        "fecha": ahora_arg.strftime("%Y-%m-%d"),
        "hora": ahora_arg.strftime("%H:%M"),
        "exchange": exchange_name,
        "symbol": symbol,
        "par": par_limpio,
        "tipo": tipo,
        "timeframe": timeframe,
        "entrada": float(entrada),
        "tp": float(tp),
        "sl": float(sl),
        "estado": "EN_CURSO",
        "max_pct": 0.0,
        "actual_pct": 0.0
    })

def obtener_velas_seguro(exchange, symbol, timeframe, limit=230, intentos=3):
    for intento in range(intentos):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        except Exception as e:
            if intento < intentos - 1:
                time.sleep(2.0)
            else:
                raise e
def calcular_indicadores(df):
    df["ema10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["ema30"] = df["close"].ewm(span=30, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    length = 20
    mult_bb = 2.0
    mult_kc = 1.5

    basis = df["close"].rolling(window=length).mean()
    dev = mult_bb * df["close"].rolling(window=length).std(ddof=0)
    upper_bb = basis + dev
    lower_bb = basis - dev

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    rangema = tr.rolling(window=length).mean()
    ma_kc = df["close"].rolling(window=length).mean()
    upper_kc = ma_kc + rangema * mult_kc
    lower_kc = ma_kc - rangema * mult_kc

    df["sqz_on"] = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    df["sqz_off"] = (lower_bb < lower_kc) & (upper_bb > upper_kc)

    highest_h = df["high"].rolling(window=length).max()
    lowest_l = df["low"].rolling(window=length).min()
    avg_hl = (highest_h + lowest_l) / 2
    avg_hl_sma = (avg_hl + basis) / 2
    delta = df["close"] - avg_hl_sma

    def linreg(series):
        y = series.values
        x = np.arange(len(y))
        if np.isnan(y).any():
            return np.nan
        m, b = np.polyfit(x, y, 1)
        return m * (len(y) - 1) + b

    df["sqz_val"] = delta.rolling(window=length).apply(linreg, raw=False)

    delta_rsi = df["close"].diff()
    gain = (delta_rsi.where(delta_rsi > 0, 0)).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta_rsi.where(delta_rsi < 0, 0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_move = df["high"] - df["high"].shift(1)
    down_move = df["low"].shift(1) - df["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["vol_sma"] = df["volume"].rolling(window=20).mean()
    df["rvol"] = df["volume"] / df["vol_sma"]

    return df

def sin_absorcion_fuerte(df, timeframe):
    v = df.iloc[-2]
    atr = v["atr"]
    if pd.isna(atr) or atr <= 0:
        return False

    rango = v["high"] - v["low"]
    if rango <= 0:
        return True

    ult12 = df.iloc[-14:-2]
    rango_pct_medio = ((ult12["high"] - ult12["low"]) / ult12["close"]).mean() * 100
    tope_pct = 10.0 if timeframe == "4h" else 6.0
    if rango_pct_medio > tope_pct:
        return False

    cuerpo = abs(v["close"] - v["open"])
    mecha_sup = v["high"] - max(v["open"], v["close"])
    mecha_inf = min(v["open"], v["close"]) - v["low"]

    if timeframe == "4h":
        if rango > (atr * 1.7):
            return False
        if (mecha_sup / rango) > 0.32 or (mecha_inf / rango) > 0.38:
            return False
        if rango > (atr * 0.5) and mecha_sup > (cuerpo * 1.4):
            return False
        recientes = df.iloc[-4:-1]
        if ((recientes["high"] - recientes["low"]) > (atr * 2.0)).any():
            return False
        return True

    if rango > (atr * 2.5):
        return False
    if (mecha_sup / rango) > 0.45 or (mecha_inf / rango) > 0.50:
        return False
    if rango > (atr * 0.6) and mecha_sup > (cuerpo * 2.2):
        return False
    return True

def detectar_liquidaciones_50x_100x(df):
    ventana = df.iloc[-38:-2]
    if len(ventana) < 20:
        return False
    soporte_previo = ventana["low"].min()
    resistencia_previa = ventana["high"].max()
    ultimas = df.iloc[-5:-1]
    min_reciente = ultimas["low"].min()
    max_reciente = ultimas["high"].max()
    cierre_actual = df.iloc[-2]["close"]

    caida_pct = ((soporte_previo - min_reciente) / soporte_previo) * 100
    if 0.8 <= caida_pct <= 2.6 and cierre_actual > soporte_previo:
        return True

    ruptura_pct = ((max_reciente - resistencia_previa) / resistencia_previa) * 100
    if 0.8 <= ruptura_pct <= 2.6 and cierre_actual > resistencia_previa:
        return True

    return False

def obtener_contexto_superior(exchange, symbol, tf_superior):
    try:
        ohlcv_sup = obtener_velas_seguro(exchange, symbol, timeframe=tf_superior, limit=215)
        if not ohlcv_sup or len(ohlcv_sup) < 205:
            return "Sin datos"
        dfs = pd.DataFrame(ohlcv_sup, columns=["timestamp", "open", "high", "low", "close", "volume"])
        dfs = calcular_indicadores(dfs)
        vs = dfs.iloc[-2]
        ps = dfs.iloc[-3]

        if vs["close"] > vs["ema200"]:
            return "Alcista"
        elif vs["sqz_val"] > ps["sqz_val"]:
            return "En recuperación"
        else:
            return "Bajista"
    except Exception:
        return "No disponible"

def etiqueta_commodity(symbol):
    s = symbol.upper()
    if any(k in s for k in ("GOLD", "XAU", "PAXG", "XAUT")):
        return "🥇 ORO - "
    if any(k in s for k in ("SILVER", "XAG")):
        return "🥈 PLATA - "
    if any(k in s for k in ("OIL", "WTI", "BRENT")):
        return "🛢️ PETRÓLEO - "
    return ""

def es_commodity_permitido(symbol):
    s = symbol.upper()
    return any(k in s for k in ("GOLD", "SILVER", "OIL", "WTI", "BRENT", "XAU", "XAG", "PAXG", "XAUT"))

def crear_exchange(nombre_real):
    headers_navegador = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }
    return ccxt.bingx({
        "enableRateLimit": True,
        "headers": headers_navegador,
        "options": {"defaultType": "spot"},
    })
    
def obtener_top_pares(exchange, tickers=None):
    if tickers is None:
        tickers = exchange.fetch_tickers()
    pares_vol = []
    pares_gainers = []
    commodities_encontrados = []
    prefijos_excluir = ("NCSK", "NCFX", "NCID")
    monedas_estables = (
        "USDC/USDT", "FDUSD/USDT", "TUSD/USDT", "USDP/USDT",
        "BUSD/USDT", "DAI/USDT", "EUR/USDT", "USDD/USDT", "PYUSD/USDT",
    )
    bases_excluir = {
        "STETH", "BETH", "MSTRX", "INTCB", "NVDAON",
        "XQQQ", "XTQQQ", "XAAPL", "XTSLA", "XAVGO", "XMU", "XTSEM",
    }

    for symbol, data in tickers.items():
        base = symbol.split("/")[0].upper()
        if (
            symbol.startswith(prefijos_excluir)
            or symbol.startswith(monedas_estables)
            or base in bases_excluir
        ):
            continue

        es_valido = symbol.endswith("/USDT") and ":" not in symbol
        if not es_valido:
            continue

        vol = float(data.get("quoteVolume") or 0)

        if es_commodity_permitido(symbol):
            if vol > 500 or symbol.startswith("NCCO"):
                commodities_encontrados.append(symbol)
            continue
        elif symbol.startswith("NCCO"):
            continue

        if vol < VOL_MIN_USDT:
            continue

        pares_vol.append((symbol, vol))

        pct = data.get("percentage")
        if pct is None and data.get("open") and data.get("last") and float(data["open"]) > 0:
            pct = ((float(data["last"]) - float(data["open"])) / float(data["open"])) * 100
        if pct is not None and float(pct) > 5.0:
            pares_gainers.append((symbol, float(pct)))

    pares_vol.sort(key=lambda item: item[1], reverse=True)
    lista_final = [p[0] for p in pares_vol[:200]]

    for sym_c in commodities_encontrados:
        if sym_c not in lista_final:
            lista_final.append(sym_c)

    pares_gainers.sort(key=lambda item: item[1], reverse=True)
    for sym_g, _ in pares_gainers[:25]:
        if sym_g not in lista_final:
            lista_final.append(sym_g)

    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final

def escanear_exchange(nombre_real, timeframe, stats, exchange=None, top_pares=None):
    cooldown_map = {"1h": 180, "4h": 480}
    cooldown_min = cooldown_map.get(timeframe, 180)
    tf_superior = "4h" if timeframe == "1h" else "1d"
    etiqueta_sup = "Gráfico 4H" if timeframe == "1h" else "Gráfico 1D"

    print(f"Escaneando {nombre_real.upper()} - SPOT ({timeframe})...")
    try:
        if exchange is None:
            exchange = crear_exchange(nombre_real)
        if top_pares is None:
            top_pares = obtener_top_pares(exchange)
    except Exception as e:
        print(f"Sin acceso a {nombre_real} (spot {timeframe}): {e}")
        return []

    historial = cargar_historial()
    alertas_bloque = []

    for symbol in top_pares:
        try:
            ohlcv = obtener_velas_seguro(exchange, symbol, timeframe=timeframe, limit=230)
            if not ohlcv or len(ohlcv) < 210:
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)

            v = df.iloc[-2]
            prev = df.iloc[-3]
            prev2 = df.iloc[-4]

            precio = v["close"]
            par_limpio = symbol.replace(":USDT", "")
            prefijo_comm = etiqueta_commodity(par_limpio)
            base_moneda = par_limpio.split("/")[0].upper()
            es_favorita = base_moneda in MIS_MONEDAS

            adx_ok = v["adx"] > 18
            vol_ok = v["rvol"] >= 1.0
            absorcion_ok = True if es_favorita else sin_absorcion_fuerte(df, timeframe)

            emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
            sqz_bull = v["sqz_val"] > 0 and v["sqz_val"] > prev["sqz_val"] and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
            rsi_bull = 45 <= v["rsi"] <= 72

            liq_ok = detectar_liquidaciones_50x_100x(df)
            compra_fav = es_favorita and precio > v["ema10"] and precio > v["ema30"] and v["sqz_val"] > prev["sqz_val"] and (38 <= v["rsi"] <= 78)
            condicion_compra = compra_fav or (
                absorcion_ok and (
                    (emas_bull and sqz_bull and adx_ok and vol_ok and rsi_bull)
                    or (liq_ok and precio > v["ema30"] and v["sqz_val"] > prev["sqz_val"] and vol_ok and rsi_bull)
                )
            )

            if condicion_compra:
                clave = f"spot_{timeframe}_{par_limpio}_LONG"
                if not ya_alertado(historial, clave, cooldown_min):
                    dist_sl = max(v["atr"] * 1.5, precio * (0.02 if timeframe == "1h" else 0.035))
                    sl = precio - dist_sl
                    tp = precio + (dist_sl * 1.5)
                    info_sup = obtener_contexto_superior(exchange, symbol, tf_superior)
                    hora_envio = datetime.now(TZ_ARG).strftime("%d/%m %H:%M")
                    msg = (
                        f"🟢 <b>ACTIVACIÓN DEL INDICADOR SPOT {timeframe.upper()}</b>\n"
                        f"Par: <b>{prefijo_comm}{par_limpio}</b>\n"
                        f"Precio de entrada aproximada: <b>{precio:.6g}</b>\n"
                        f"TP-GANANCIA precio venta: <b>{tp:.6g}</b>\n"
                        f"SL- Precio Perdida Controlada: <b>{sl:.6g}</b>\n"
                        f"<i>Hora: {hora_envio} hs</i>"
                    )
                    alertas_bloque.append(msg)
                    historial[clave] = datetime.now(timezone.utc).isoformat()
                    registrar_operacion(stats, nombre_real, symbol, f"{prefijo_comm}{par_limpio}", "COMPRA", timeframe.upper(), precio, tp, sl)
            else:
                rebote_ema = precio > v["ema10"] and precio < v["ema200"]
                rebote_sqz = v["sqz_val"] > prev["sqz_val"] and prev["sqz_val"] > prev2["sqz_val"] and prev2["sqz_val"] < 0
                rebote_rsi = 30 <= v["rsi"] <= 55
                rebote_vol = v["rvol"] >= 1.2
                rebote_fav = es_favorita and precio < v["ema200"] and (precio > v["open"] or precio > v["ema10"]) and v["sqz_val"] > prev["sqz_val"] and (25 <= v["rsi"] <= 60)

                if rebote_fav or (rebote_ema and rebote_sqz and rebote_rsi and rebote_vol and absorcion_ok):
                    clave = f"spot_{timeframe}_{par_limpio}_REBOTE"
                    if not ya_alertado(historial, clave, cooldown_min):
                        dist_sl = max(v["atr"] * 1.2, precio * (0.018 if timeframe == "1h" else 0.03))
                        sl = precio - dist_sl
                        tp = precio + (dist_sl * 1.67)
                        info_sup = obtener_contexto_superior(exchange, symbol, tf_superior)
                        hora_envio = datetime.now(TZ_ARG).strftime("%d/%m %H:%M")
                        msg = (
                            f"🟡 <b>ACTIVACIÓN DEL INDICADOR REBOTE {timeframe.upper()}</b>\n"
                            f"⚠️ <b>OPERACIÓN DE ALTO RIESGO</b>\n"
                            f"Par: <b>{prefijo_comm}{par_limpio}</b>\n"
                            f"Precio de entrada aproximada: <b>{precio:.6g}</b>\n"
                            f"TP-GANANCIA precio venta: <b>{tp:.6g}</b>\n"
                            f"SL- Precio Perdida Controlada: <b>{sl:.6g}</b>\n"
                            f"<i>Hora: {hora_envio} hs</i>"
                        )
                        alertas_bloque.append(msg)
                        historial[clave] = datetime.now(timezone.utc).isoformat()
                        registrar_operacion(stats, nombre_real, symbol, f"{prefijo_comm}{par_limpio}", "REBOTE", timeframe.upper(), precio, tp, sl)

        except Exception as e:
            print(f"[{nombre_real}] Error analizando {symbol}: {e}")


    guardar_historial(historial)
    print(f"[{nombre_real}] Escaneo SPOT ({timeframe}) finalizado. Alertas: {len(alertas_bloque)}")
    return alertas_bloque

def evaluar_operaciones_del_dia(stats, exchanges_cache=None, tickers_cache=None):
    ops = stats.get("operaciones", [])
    if not ops:
        return

    if exchanges_cache is None:
        exchanges_cache = {}
    if tickers_cache is None:
        tickers_cache = {}

    for exch_name in set(op["exchange"] for op in ops):
        try:
            if exch_name not in exchanges_cache:
                exchanges_cache[exch_name] = crear_exchange(exch_name)
            if exch_name not in tickers_cache:
                tickers_cache[exch_name] = exchanges_cache[exch_name].fetch_tickers()
        except Exception as e:
            print(f"Error cargando tickers para evaluar stats en {exch_name}: {e}")

    for op in ops:
        if op["estado"] != "EN_CURSO" or op["exchange"] != "bingx":
            continue
        exch_name = op["exchange"]
        sym = op["symbol"]
        entrada = op["entrada"]
        tp = op["tp"]
        sl = op["sl"]

        if sym not in tickers_cache.get(exch_name, {}):
            continue


        try:
            tk = tickers_cache.get(exch_name, {}).get(sym)
            precio_actual = float(tk["last"]) if tk and tk.get("last") else entrada
            high_ref = precio_actual
            low_ref = precio_actual

            ex = exchanges_cache.get(exch_name)
            if ex:
                velas = obtener_velas_seguro(ex, sym, timeframe="15m", limit=8)
                if velas:
                    high_ref = max(max(v[2] for v in velas), precio_actual)
                    low_ref = min(min(v[3] for v in velas), precio_actual)

            op["actual_pct"] = ((precio_actual - entrada) / entrada) * 100
            max_gain = ((high_ref - entrada) / entrada) * 100
            if max_gain > op.get("max_pct", 0.0):
                op["max_pct"] = max_gain

            if high_ref >= tp:
                op["estado"] = "ACIERTO"
                op["actual_pct"] = ((tp - entrada) / entrada) * 100
            elif low_ref <= sl:
                op["estado"] = "FALLIDA"
                op["actual_pct"] = ((sl - entrada) / entrada) * 100
        except Exception as e:
            print(f"Error evaluando operación {op['par']}: {e}")

def verificar_y_enviar_reporte_diario(stats):
    ahora_arg = datetime.now(TZ_ARG)
    hoy_str = ahora_arg.strftime("%Y-%m-%d")

    fecha_activa = stats.get("fecha_activa", hoy_str)
    ultimo_reporte = stats.get("ultimo_reporte", "")

    es_cierre_noche = (ahora_arg.hour == 23 and ahora_arg.minute >= 30 and ultimo_reporte != hoy_str)
    cambio_de_dia = (fecha_activa != hoy_str and ultimo_reporte != fecha_activa)

    if not (es_cierre_noche or cambio_de_dia):
        if fecha_activa != hoy_str:
            stats["fecha_activa"] = hoy_str
            stats["operaciones"] = []
        return

    fecha_reportar = hoy_str if es_cierre_noche else fecha_activa
    ops_dia = [op for op in stats.get("operaciones", []) if op.get("fecha") == fecha_reportar]

    total = len(ops_dia)
    if total == 0:
        msg = (
            f"📊 <b>RESUMEN ESTADÍSTICO DIARIO ({fecha_reportar})</b>\n"
            f"🕒 Cierre de jornada (00:00 hs)\n\n"
            f"No se registraron activaciones nuevas en Spot 1H / 4H durante el día de hoy."
        )
    else:
        aciertos = [o for o in ops_dia if o["estado"] == "ACIERTO"]
        fallidas = [o for o in ops_dia if o["estado"] == "FALLIDA"]
        en_curso = [o for o in ops_dia if o["estado"] == "EN_CURSO"]
        en_curso_pos = [o for o in en_curso if o["actual_pct"] > 0]

        cerradas = len(aciertos) + len(fallidas)
        win_rate_cerradas = (len(aciertos) / cerradas * 100) if cerradas > 0 else 0.0
        efectividad_global = ((len(aciertos) + len(en_curso_pos)) / total) * 100

        ops_1h = [o for o in ops_dia if o["timeframe"] == "1H"]
        ops_4h = [o for o in ops_dia if o["timeframe"] == "4H"]
        ops_compra = [o for o in ops_dia if o["tipo"] == "COMPRA"]
        ops_rebote = [o for o in ops_dia if o["tipo"] == "REBOTE"]

        mejor_op = max(ops_dia, key=lambda x: max(x.get("max_pct", 0.0), x.get("actual_pct", 0.0)))
        mejor_pct = max(mejor_op.get("max_pct", 0.0), mejor_op.get("actual_pct", 0.0))

        msg = (
            f"📊 <b>RESUMEN ESTADÍSTICO DIARIO ({fecha_reportar})</b>\n"
            f"🕒 Cierre de jornada (00:00 hs)\n\n"
            f"📌 <b>Total de señales emitidas:</b> {total}\n"
            f"• Spot 1H: {len(ops_1h)} | Spot 4H: {len(ops_4h)}\n"
            f"• Compras Comunes: {len(ops_compra)} | Rebotes Alto Riesgo: {len(ops_rebote)}\n\n"
            f"🎯 <b>Resultados del día:</b>\n"
            f"✅ Aciertos (TP alcanzado): <b>{len(aciertos)}</b>\n"
            f"❌ Fallidas (SL tocado): <b>{len(fallidas)}</b>\n"
            f"⏳ En curso: <b>{len(en_curso)}</b> ({len(en_curso_pos)} en positivo)\n\n"
            f"📈 <b>Efectividad operaciones cerradas:</b> {win_rate_cerradas:.1f}%\n"
            f"🔥 <b>Probabilidad favorable global:</b> {efectividad_global:.1f}%\n"
            f"🏆 <b>Mejor rendimiento:</b> {mejor_op['par']} ({mejor_op['tipo']} {mejor_op['timeframe']}) +{mejor_pct:.2f}%"
        )

    enviar_telegram(msg)
    stats["ultimo_reporte"] = fecha_reportar
    stats["fecha_activa"] = hoy_str if ahora_arg.hour == 0 else (ahora_arg + timedelta(hours=1)).strftime("%Y-%m-%d")
    stats["operaciones"] = []
    
def escanear_giro_btc(nombre_real, timeframe, exchange=None, historial=None):
    symbol = "BTC/USDT"
    try:
        if exchange is None:
            exchange = crear_exchange(nombre_real, False)
        if not exchange:
            return []
        ohlcv = obtener_velas_seguro(exchange, symbol, timeframe=timeframe, limit=230)
        if not ohlcv or len(ohlcv) < 35:
            return []

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = calcular_indicadores(df)
    except Exception as e:
        print(f"[{nombre_real}] Error leyendo BTC ({timeframe}): {e}")
        return []

    guardar_local = historial is None
    if historial is None:
        historial = cargar_historial()
    alertas_btc = []

    v_viva = df.iloc[-1]
    v = df.iloc[-2]
    prev = df.iloc[-3]

    umbral_brusco = 1.0 if timeframe == "1h" else 1.8
    var_viva = ((v_viva["close"] - v_viva["open"]) / v_viva["open"]) * 100
    var_cerrada = ((v["close"] - v["open"]) / v["open"]) * 100

    # 1. Giro brusco a la baja (vela viva o última cerrada con volumen)
    if var_viva <= -umbral_brusco and v_viva["rvol"] >= 1.3:
        var_brusca = var_viva
        precio_brusco = v_viva["close"]
    elif var_cerrada <= -umbral_brusco and v["rvol"] >= 1.3:
        var_brusca = var_cerrada
        precio_brusco = v["close"]
    else:
        var_brusca = None
        precio_brusco = None

    if var_brusca is not None:
        clave = f"btc_giro_spot_{timeframe}_BRUSCO_BAJA"
        if not ya_alertado(historial, clave, 45):
            msg = (
                f"🚨 <b>BTC CAYENDO CON FUERZA ({timeframe.upper()})</b>\n"
                f"Precio actual: <b>{precio_brusco:.6g}</b> ({var_brusca:+.2f}%)\n"
                f"🛑 <b>Si tenés operaciones abiertas en 1H o 4H, evaluá salir</b> o mover tu salida al precio de entrada si ya subieron."
            )
            alertas_btc.append(msg)
            historial[clave] = datetime.now(timezone.utc).isoformat()

    # 2. Cambio normal a la baja (cruce de EMA10 y EMA30 en última vela cerrada)
    cruce_baja = v["ema10"] < v["ema30"] and prev["ema10"] >= prev["ema30"]
    if cruce_baja:
        clave = f"btc_giro_spot_{timeframe}_NORMAL_BAJA"
        if not ya_alertado(historial, clave, 90):
            msg = (
                f"🧭 <b>BTC CAMBIANDO A LA BAJA ({timeframe.upper()})</b>\n"
                f"Precio actual: <b>{v['close']:.6g}</b> ({var_cerrada:+.2f}%)\n"
                f"⚠️ <b>Precaución:</b> si tenés operaciones abiertas en 1H o 4H, cuidá tu salida o asegurá ganancias."
            )
            alertas_btc.append(msg)
            historial[clave] = datetime.now(timezone.utc).isoformat()

    if guardar_local:
        guardar_historial(historial)
    return alertas_btc

if __name__ == "__main__":
    stats = cargar_stats()
    evaluar_operaciones_del_dia(stats)

    for exch in ("bingx",):
        alertas_exch = []
        alertas_exch.extend(escanear_exchange(exch, "1h", stats))
        alertas_exch.extend(escanear_exchange(exch, "4h", stats))
        alertas_exch.extend(escanear_giro_btc(exch, "1h"))
        alertas_exch.extend(escanear_giro_btc(exch, "4h"))

        if alertas_exch:
            for bloque in alertas_exch:
                enviar_telegram(bloque)
                time.sleep(0.5)
        else:
            print(f"[{exch.upper()}] Escaneo finalizado sin alertas nuevas.")

    evaluar_operaciones_del_dia(stats)
    verificar_y_enviar_reporte_diario(stats)
    guardar_stats(stats)
