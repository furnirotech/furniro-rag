#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Name: get_tables.py

Description: Extrae las tablas de interés a partir de seed.sql file.

Date: 10 Dic 2026

Version: 2.1.

"""
# Importar librerias
from pathlib import Path
import sqlglot
import pandas as pd

#Set paths
# Paths relativos
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_PATH = PROJECT_ROOT / "seed.sql"
DATA_PATH = PROJECT_ROOT / "datos_csv"
DATA_PATH.mkdir(exist_ok=True)

#Definir función de extracción tablas
def get_table(path_sql_file, out_path, table_name, dialecto="postgres"):
    sql = Path(path_sql_file).read_text(encoding="utf-8")
    rows = []
    for stmt in sqlglot.parse(sql, read=dialecto):
        sql_table = stmt.find(sqlglot.exp.Table)
        if isinstance(stmt, sqlglot.exp.Insert) and sql_table and sql_table.name == table_name:
            cabecera = [c.name for c in stmt.this.expressions]
            for tupla in stmt.expression.expressions:
                vals = [None if isinstance(v, sqlglot.exp.Null) else v.name for v in tupla.expressions]
                rows.append(dict(zip(cabecera, vals)))
    #Guardar resultados en pandas df
    df = pd.DataFrame(rows)
    df.to_csv(out_path / f"{table_name}.csv", index=False)

#Programa main
def main():
    #Get products table
    get_table(SQL_PATH, DATA_PATH, "products", dialecto="postgres")
    #Get product_images table
    get_table(SQL_PATH, DATA_PATH, "product_images", dialecto="postgres")
    #Get categories table
    get_table(SQL_PATH, DATA_PATH, "categories", dialecto="postgres")

if __name__ == "__main__":
    main()