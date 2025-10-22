#!/usr/bin/env python3
"""
Art Generator using Toto Time Series Forecasting

This script processes an image, identifies green pixels, and replaces them
with shades of grey predicted by the Toto time-series forecasting model.
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# It's better to have this at the top level if it's a constant
from toto_forecast import TotoForecaster

# --- Constants ---
# A greenish color to be replaced.
# Using a specific color allows for more artistic control.
TINT_COLOR = np.array([146, 212, 139]) 

# A base grey color for distance calculation.
BASE_COLOR = np.array([128, 128, 128]) 

# How close a color needs to be to the TINT_COLOR to be considered "tinted".
# Lower values are stricter. A value of 80 is a good starting point.
DISTANCE_THRESHOLD = 80

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s: %(message)s')
logger = logging.getLogger(__name__)

# Silence the verbose loggers from the forecasting library by default
logging.getLogger("toto_forecast").setLevel(logging.WARNING)
logging.getLogger("inference.forecaster").setLevel(logging.WARNING)
logging.getLogger("model.toto").setLevel(logging.WARNING)


def get_luminance(r, g, b):
    """Calculate the luminance of a pixel."""
    return 0.299 * r + 0.587 * g + 0.114 * b


def color_distance(c1, c2):
    """Calculates the Euclidean distance between two RGB colors."""
    return np.sqrt(np.sum((c1 - c2) ** 2))


def is_tinted(r, g, b):
    """
    Determines if a pixel is "greenish".
    A pixel is considered green if its green channel is dominant
    and it's not a shade of grey (where R, G, and B are very close).
    """
    # To avoid classifying greys as tinted, check if components are far apart.
    # We define "close" as a difference of 20 or less on a 0-255 scale.
    is_grey = abs(r - g) < 20 and abs(g - b) < 20 and abs(r - b) < 20
    
    # It's tinted if the green component is the strongest and it's not a grey pixel.
    return g > r and g > b and not is_grey


def _process_column_global_history(x, height, source_pixels, output_pixels, forecaster, global_luminance_history, min_history):
    """
    Processes a single column using the global history method.
    Returns the number of pixels replaced in this column.
    """
    replaced_in_col = 0
    current_column_non_tinted_lum = []
    
    # First pass: identify and copy non-tinted pixels, gathering their luminance
    for y in range(height):
        if not is_tinted(*source_pixels[x, y]):
            pixel_val = source_pixels[x, y]
            output_pixels[x, y] = pixel_val
            current_column_non_tinted_lum.append(get_luminance(*pixel_val))

    # Second pass: find tinted blocks and fill them using global history
    y = 0
    while y < height:
        if is_tinted(*source_pixels[x, y]):
            tinted_block_start = y
            while y < height and is_tinted(*source_pixels[x, y]):
                y += 1
            tinted_block_end = y
            block_length = tinted_block_end - tinted_block_start
            
            if len(global_luminance_history) >= min_history:
                history_np = np.array(global_luminance_history, dtype=np.float32)
                forecast_result = forecaster.forecast(history_np, horizon=block_length)
                forecast_values = np.clip(forecast_result['forecast'], 0, 255).astype(int)
                
                for i in range(block_length):
                    grey_val = forecast_values[i]
                    output_pixels[x, tinted_block_start + i] = (grey_val, grey_val, grey_val)
            else:
                for i in range(block_length):
                    output_pixels[x, tinted_block_start + i] = (128, 128, 128)
            
            replaced_in_col += block_length
        else:
            y += 1
            
    # Add this column's luminance to global history for the *next* column
    global_luminance_history.extend(current_column_non_tinted_lum)
    return replaced_in_col


def _process_column_local_history(x, height, source_pixels, output_pixels, forecaster, min_history):
    """
    Processes a single column using only its own longest block of non-tinted pixels.
    Returns the number of pixels replaced in this column.
    """
    # First pass: Find the single longest block of non-tinted pixels
    longest_block = {'start': -1, 'len': 0}
    current_block = {'start': -1, 'len': 0}
    for y in range(height):
        if not is_tinted(*source_pixels[x, y]):
            if current_block['start'] == -1:
                current_block['start'] = y
            current_block['len'] += 1
        else:
            if current_block['len'] > longest_block['len']:
                longest_block = current_block.copy()
            current_block = {'start': -1, 'len': 0}
    if current_block['len'] > longest_block['len']:
        longest_block = current_block.copy()

    # Second pass: Preserve all non-tinted pixels by copying them first
    for y in range(height):
        if not is_tinted(*source_pixels[x, y]):
            output_pixels[x, y] = source_pixels[x, y]

    replaced_in_col = 0
    # Third pass: Forecast and fill the remaining (tinted) gaps
    if longest_block['len'] >= min_history:
        history_lum = [get_luminance(*source_pixels[x, y]) for y in range(longest_block['start'], longest_block['start'] + longest_block['len'])]
        history_np = np.array(history_lum, dtype=np.float32)
        
        # Forecast upwards, only if there is space to fill
        forecast_up = np.array([])
        if longest_block['start'] > 0:
            history_for_up = np.flip(history_np)
            forecast_up_res = forecaster.forecast(history_for_up, horizon=longest_block['start'])
            forecast_up = np.clip(forecast_up_res['forecast'], 0, 255).astype(int)
        
        # Forecast downwards, only if there is space to fill
        forecast_down = np.array([])
        horizon_down = height - (longest_block['start'] + longest_block['len'])
        if horizon_down > 0:
            forecast_down_res = forecaster.forecast(history_np, horizon=horizon_down)
            forecast_down = np.clip(forecast_down_res['forecast'], 0, 255).astype(int)

        # Fill upwards from the history block
        for i in range(longest_block['start']):
            if is_tinted(*source_pixels[x, i]):
                # Check that an upward forecast was actually generated
                if i < len(forecast_up):
                    grey_val = forecast_up[longest_block['start'] - 1 - i]
                    output_pixels[x, i] = (grey_val, grey_val, grey_val)
                    replaced_in_col += 1
        
        # Fill downwards from the history block
        for i in range(horizon_down):
            y_idx = longest_block['start'] + longest_block['len'] + i
            if is_tinted(*source_pixels[x, y_idx]):
                # Check that a downward forecast was actually generated
                if i < len(forecast_down):
                    grey_val = forecast_down[i]
                    output_pixels[x, y_idx] = (grey_val, grey_val, grey_val)
                    replaced_in_col += 1
    else:
        # Not enough history, fill all tinted areas with default grey
        for y in range(height):
            if is_tinted(*source_pixels[x, y]):
                output_pixels[x, y] = (128, 128, 128)
                replaced_in_col += 1
    
    return replaced_in_col


def process_image(image_path: str, output_path: str, forecaster: 'TotoForecaster', mode: str, min_history: int = 12):
    """
    Processes an image column-by-column, using one of two modes:
    1. 'global': Uses a history of all previously seen non-tinted pixels.
    2. 'column': Uses only the longest non-tinted block within the current column.
    """
    try:
        source_image = Image.open(image_path).convert('RGB')
        logger.info(f"Successfully loaded image '{image_path}' ({source_image.width}x{source_image.height}).")
    except FileNotFoundError:
        logger.error(f"Image file not found at '{image_path}'. Please check the path.")
        return

    width, height = source_image.size
    
    output_image = Image.new('RGB', (width, height))
    output_pixels = output_image.load()
    source_pixels = source_image.load()
    
    total_pixels = width * height
    replaced_pixels_count = 0
    
    global_luminance_history = []

    logger.info(f"Starting column processing with '{mode}' history mode...")

    for x in tqdm(range(width), desc=f"Processing ({mode} mode)"):
        if mode == 'global':
            replaced_in_col = _process_column_global_history(
                x, height, source_pixels, output_pixels, forecaster, global_luminance_history, min_history
            )
        else: # mode == 'column'
            replaced_in_col = _process_column_local_history(
                x, height, source_pixels, output_pixels, forecaster, min_history
            )
        
        replaced_pixels_count += replaced_in_col
        
        # Save the output image after each column is processed
        output_image.save(output_path)

    logger.info(f"Processing complete. Final image saved to '{output_path}'.")

    if total_pixels > 0:
        percent_replaced = (replaced_pixels_count / total_pixels) * 100
        print("\n--- Art Generation Complete ---")
        print(f"Processing Mode: '{mode}'")
        print(f"Replaced {replaced_pixels_count:,} tinted pixels with forecasts.")
        if mode == 'global':
            print(f"Total history points used by final column: {len(global_luminance_history):,}")
        print(f"Percentage of pixels filled in by Toto: {percent_replaced:.2f}%")


def main():
    """Main function to run the art generator."""
    parser = argparse.ArgumentParser(
        description="Generate algorithmic art from an image using time-series forecasting.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("image_path", help="Path to the source image file.")
    parser.add_argument("output_path", help="Path to save the generated art.")
    parser.add_argument(
        "--mode", 
        type=str, 
        default="global", 
        choices=["global", "column"],
        help="Forecasting mode. 'global' uses history from all previous columns. "
             "'column' uses history only from within the current column."
    )
    parser.add_argument(
        "--min-history", 
        type=int, 
        default=12,
        help="Minimum number of non-tinted pixels required to start forecasting."
    )
    args = parser.parse_args()

    # Initialize the forecaster once
    try:
        logger.info("Initializing Toto forecaster...")
        forecaster = TotoForecaster()
        # Trigger a dummy forecast to preload the model without logging spam
        forecaster.forecast(np.random.rand(args.min_history), horizon=1)
        logger.info("Forecaster ready.")
    except Exception as e:
        logger.error(f"Failed to initialize the Toto forecaster: {e}", exc_info=True)
        logger.error("Please ensure the 'toto' library is correctly set up (run 'python setup_toto.py').")
        sys.exit(1)
        
    process_image(
        image_path=args.image_path,
        output_path=args.output_path,
        forecaster=forecaster,
        mode=args.mode,
        min_history=args.min_history
    )


if __name__ == "__main__":
    main() 